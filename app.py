"""
MailIntel — Email Threat-Intelligence Demo
===========================================
Single-file Streamlit app: ingests mail-flow metadata (sample or CSV
upload), normalizes it, clusters related messages into campaigns via
unsupervised DBSCAN over content + infrastructure similarity, builds a
sender/domain/attachment/department graph, applies local reputation
heuristics (no paid APIs), and exports STIX 2.1 bundles for SIEM/SOAR.

Runs fully offline except for an OPTIONAL best-effort WHOIS lookup,
which is off by default and never blocks the app if unavailable.

Deploy target: Streamlit Community Cloud / Hugging Face Spaces.
No API keys required.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import random
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import networkx as nx
import numpy as np
import pandas as pd
import streamlit as st
from scipy.sparse import csr_matrix, hstack
from sklearn.cluster import DBSCAN
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

try:
    import Levenshtein
    _HAVE_LEV = True
except ImportError:
    _HAVE_LEV = False

try:
    from stix2 import Bundle, Grouping, Indicator
    _HAVE_STIX = True
except ImportError:
    _HAVE_STIX = False

try:
    from pyvis.network import Network
    _HAVE_PYVIS = True
except ImportError:
    _HAVE_PYVIS = False


# =============================================================================
# SECTION 1 — Sample data generator (synthetic, no real PII/domains)
# =============================================================================

DEPARTMENTS = ["Finance", "HR", "Engineering", "Sales", "Legal", "Executive", "IT"]
RECIPIENT_NAMES = [
    "j.doe", "a.smith", "m.chen", "s.patel", "k.nguyen", "r.brown",
    "l.garcia", "t.oconnor", "f.rossi", "y.tanaka", "b.johnson", "c.lee",
]
CAMPAIGN_TEMPLATES = [
    {
        "name": "invoice-lure",
        "subject_patterns": ["Invoice #{n} Overdue", "Payment Required - INV{n}", "Outstanding Invoice {n}"],
        "domain_bases": ["invoice-secure", "billing-portal", "acct-verify"],
        "tlds": [".xyz", ".top", ".click"],
        "targets": ["Finance", "Executive"],
        "attach_ext": "pdf",
    },
    {
        "name": "hr-benefits-lure",
        "subject_patterns": ["Action Required: {n} Benefits Update", "HR Notice {n}", "Open Enrollment {n} Reminder"],
        "domain_bases": ["hr-benefits-portal", "employee-self-service", "benefits-update"],
        "tlds": [".info", ".online", ".xyz"],
        "targets": ["HR", "Engineering", "Sales"],
        "attach_ext": "docx",
    },
    {
        "name": "credential-harvest",
        "subject_patterns": ["Password Expiry Notice {n}", "Mailbox Storage Full {n}", "Verify Your Account {n}"],
        "domain_bases": ["secure-login-verify", "mail-account-check", "webmail-update"],
        "tlds": [".top", ".click", ".site"],
        "targets": ["IT", "Executive", "Legal", "Sales"],
        "attach_ext": None,
    },
    {
        "name": "shipping-lure",
        "subject_patterns": ["Delivery Failed {n}", "Package Held - Ref {n}", "Customs Fee Due {n}"],
        "domain_bases": ["parcel-tracking", "shipment-status", "delivery-notice"],
        "tlds": [".xyz", ".info", ".online"],
        "targets": ["Sales", "Engineering", "HR"],
        "attach_ext": "html",
    },
]
BENIGN_DOMAINS = ["newsletter-updates.com", "vendor-notifications.net", "partner-comms.org"]


def _rand_ip():
    return f"{random.randint(1,223)}.{random.randint(0,255)}.{random.randint(0,255)}.{random.randint(1,254)}"


def _fake_sha256(seed: str) -> str:
    return hashlib.sha256(seed.encode()).hexdigest()


def generate_sample_dataset(n_messages: int = 220) -> pd.DataFrame:
    """Synthetic dataset with several embedded phishing campaigns (reused
    infra/subject patterns, rotating domains per wave) plus benign noise."""
    random.seed(42)
    rows = []
    start = datetime.now(timezone.utc) - timedelta(days=45)

    campaign_infra = {}
    for tmpl in CAMPAIGN_TEMPLATES:
        waves = []
        for _ in range(random.randint(2, 4)):
            base = random.choice(tmpl["domain_bases"])
            tld = random.choice(tmpl["tlds"])
            domain = f"{base}-{random.randint(100,999)}{tld}"
            waves.append({
                "domain": domain,
                "ip": _rand_ip(),
                "sender_local": random.choice(["notifications", "no-reply", "admin", "support", "billing"]),
            })
        campaign_infra[tmpl["name"]] = waves

    msg_id = 1
    for tmpl in CAMPAIGN_TEMPLATES:
        n_this_campaign = n_messages // (len(CAMPAIGN_TEMPLATES) + 1)
        for _ in range(n_this_campaign):
            wave = random.choice(campaign_infra[tmpl["name"]])
            n = random.randint(1000, 9999)
            subject = random.choice(tmpl["subject_patterns"]).format(n=n)
            sender = f"{wave['sender_local']}@{wave['domain']}"
            dept = random.choice(tmpl["targets"])
            recipient = f"{random.choice(RECIPIENT_NAMES)}@corp.example"
            url = f"http://{wave['domain']}/verify?id={n}"
            attach_hash = _fake_sha256(f"{tmpl['name']}-{wave['domain']}-{n % 7}") if tmpl["attach_ext"] else None
            attach_name = f"doc_{n}.{tmpl['attach_ext']}" if tmpl["attach_ext"] else None
            ts = start + timedelta(hours=random.randint(0, 45 * 24))
            rows.append({
                "message_id": f"MSG-{msg_id:05d}", "timestamp": ts, "sender": sender,
                "sender_domain": wave["domain"], "sender_ip": wave["ip"], "recipient": recipient,
                "recipient_department": dept, "subject": subject, "urls": url,
                "attachment_name": attach_name, "attachment_sha256": attach_hash,
            })
            msg_id += 1

    n_noise = n_messages - len(rows)
    for _ in range(max(n_noise, 0)):
        domain = random.choice(BENIGN_DOMAINS)
        n = random.randint(1000, 9999)
        ts = start + timedelta(hours=random.randint(0, 45 * 24))
        rows.append({
            "message_id": f"MSG-{msg_id:05d}", "timestamp": ts, "sender": f"updates@{domain}",
            "sender_domain": domain, "sender_ip": _rand_ip(),
            "recipient": f"{random.choice(RECIPIENT_NAMES)}@corp.example",
            "recipient_department": random.choice(DEPARTMENTS), "subject": f"Weekly digest #{n}",
            "urls": f"https://{domain}/digest/{n}", "attachment_name": None, "attachment_sha256": None,
        })
        msg_id += 1

    return pd.DataFrame(rows).sample(frac=1.0, random_state=42).reset_index(drop=True)


REQUIRED_COLUMNS = [
    "message_id", "timestamp", "sender", "sender_domain", "sender_ip",
    "recipient", "recipient_department", "subject", "urls",
    "attachment_name", "attachment_sha256",
]


def normalize_uploaded_csv(raw: pd.DataFrame) -> tuple[pd.DataFrame | None, list[str]]:
    """Validates/normalizes an uploaded CSV against the expected schema.
    Returns (dataframe_or_None, list_of_errors)."""
    errors = []
    missing = [c for c in REQUIRED_COLUMNS if c not in raw.columns]
    if missing:
        errors.append(f"Missing required columns: {', '.join(missing)}")
        return None, errors
    df = raw.copy()
    try:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
    except Exception:
        errors.append("Could not parse 'timestamp' column as datetime.")
    if df["timestamp"].isna().all():
        errors.append("No valid timestamps found after parsing.")
    return df, errors


# =============================================================================
# SECTION 2 — Local enrichment heuristics (no paid APIs)
# =============================================================================

SUSPICIOUS_TLDS = {
    ".xyz", ".top", ".click", ".info", ".online", ".site", ".club",
    ".work", ".loan", ".gq", ".tk", ".ml", ".cf", ".ga", ".icu",
}
WATCHED_BRANDS = [
    "microsoft", "office365", "outlook", "google", "gmail", "docusign",
    "paypal", "apple", "amazon", "dropbox", "onedrive", "sharepoint",
    "bankofamerica", "wellsfargo", "chase", "adobe", "zoom",
]


def _levenshtein(a: str, b: str) -> int:
    if _HAVE_LEV:
        return Levenshtein.distance(a, b)
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = cur
    return prev[-1]


def shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    probs = [s.count(c) / len(s) for c in set(s)]
    return -sum(p * math.log2(p) for p in probs)


def domain_base(domain: str) -> str:
    parts = domain.lower().split(".")
    return parts[-2] if len(parts) >= 2 else domain.lower()


@dataclass
class DomainSignals:
    domain: str
    tld_suspicious: bool = False
    typosquat_brand: str | None = None
    typosquat_distance: int | None = None
    hostname_entropy: float = 0.0
    has_digit_suffix: bool = False
    whois_age_days: int | None = None
    whois_status: str = "not_attempted"
    risk_score: int = 0
    risk_reasons: list[str] = field(default_factory=list)


def score_domain(domain: str, attempt_whois: bool = False) -> DomainSignals:
    domain = domain.strip().lower()
    sig = DomainSignals(domain=domain)

    for tld in SUSPICIOUS_TLDS:
        if domain.endswith(tld):
            sig.tld_suspicious = True
            sig.risk_score += 15
            sig.risk_reasons.append(f"TLD {tld} frequently abused in phishing")
            break

    base = domain_base(domain)
    tokens = [base] + [t for t in re.split(r"[-_.]", base) if len(t) > 3]
    best_brand, best_dist, best_token = None, 999, None
    for token in tokens:
        for brand in WATCHED_BRANDS:
            d = _levenshtein(token, brand)
            if d < best_dist:
                best_brand, best_dist, best_token = brand, d, token
    if best_dist <= 2 and best_brand != best_token:
        sig.typosquat_brand = best_brand
        sig.typosquat_distance = best_dist
        sig.risk_score += max(0, 25 - best_dist * 5)
        sig.risk_reasons.append(f"Close edit-distance ({best_dist}) to brand '{best_brand}'")

    sig.hostname_entropy = round(shannon_entropy(base), 2)
    if sig.hostname_entropy > 3.6 and len(base) > 8:
        sig.risk_score += 10
        sig.risk_reasons.append("High-entropy hostname label (possibly auto-generated)")

    if re.search(r"-\d{2,4}$", base):
        sig.has_digit_suffix = True
        sig.risk_score += 8
        sig.risk_reasons.append("Numeric suffix suggests templated bulk registration")

    if attempt_whois:
        try:
            import whois
            w = whois.whois(domain)
            created = w.creation_date
            if isinstance(created, list):
                created = created[0] if created else None
            if created:
                if created.tzinfo is None:
                    created = created.replace(tzinfo=timezone.utc)
                age_days = (datetime.now(timezone.utc) - created).days
                sig.whois_age_days = age_days
                sig.whois_status = "ok"
                if age_days < 30:
                    sig.risk_score += 25
                    sig.risk_reasons.append(f"Domain registered {age_days}d ago (very new)")
                elif age_days < 180:
                    sig.risk_score += 10
                    sig.risk_reasons.append(f"Domain registered {age_days}d ago (recent)")
            else:
                sig.whois_status = "failed"
        except Exception:
            sig.whois_status = "failed"
    else:
        sig.whois_status = "skipped"

    sig.risk_score = min(sig.risk_score, 100)
    return sig


@st.cache_data(show_spinner=False)
def score_dataframe_cached(domains: tuple, attempt_whois: bool) -> dict:
    return {d: score_domain(d, attempt_whois=attempt_whois) for d in domains}


# =============================================================================
# SECTION 3 — Unsupervised campaign clustering
# =============================================================================

def _normalize_subject(subject) -> str:
    if not isinstance(subject, str):
        return ""
    s = subject.lower()
    s = re.sub(r"\d+", " NUM ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def build_feature_matrix(df: pd.DataFrame):
    subj_norm = df["subject"].fillna("").map(_normalize_subject)
    tfidf = TfidfVectorizer(max_features=300, ngram_range=(1, 2), min_df=1)
    X_text = tfidf.fit_transform(subj_norm)
    X_text = normalize(X_text) * 1.0

    def one_hot(col, weight):
        vals = df[col].fillna("__missing__").astype(str)
        cats = pd.Categorical(vals)
        n = len(cats.categories)
        rows = np.arange(len(vals))
        cols = cats.codes
        data = np.full(len(vals), weight, dtype=float)
        missing_idx = list(cats.categories).index("__missing__") if "__missing__" in cats.categories else None
        keep = cols != missing_idx if missing_idx is not None else np.ones(len(vals), dtype=bool)
        return csr_matrix((data[keep], (rows[keep], cols[keep])), shape=(len(vals), n))

    X_domain = one_hot("sender_domain", weight=0.5)
    X_ip = one_hot("sender_ip", weight=0.4)
    X_hash = one_hot("attachment_sha256", weight=0.9)

    return hstack([X_text, X_domain, X_ip, X_hash]).tocsr(), tfidf


def cluster_campaigns(df: pd.DataFrame, eps: float = 0.6, min_samples: int = 3) -> pd.DataFrame:
    if len(df) < min_samples:
        out = df.copy()
        out["campaign_cluster"] = -1
        return out
    X, _ = build_feature_matrix(df)
    model = DBSCAN(eps=eps, min_samples=min_samples, metric="cosine")
    out = df.copy()
    out["campaign_cluster"] = model.fit_predict(X)
    return out


def campaign_summary(df: pd.DataFrame) -> pd.DataFrame:
    clustered = df[df["campaign_cluster"] != -1]
    if clustered.empty:
        return pd.DataFrame(columns=[
            "campaign_cluster", "message_count", "first_seen", "last_seen",
            "unique_domains", "unique_senders", "top_department", "sample_subject",
        ])
    rows = []
    for cid, g in clustered.groupby("campaign_cluster"):
        rows.append({
            "campaign_cluster": cid, "message_count": len(g),
            "first_seen": g["timestamp"].min(), "last_seen": g["timestamp"].max(),
            "unique_domains": g["sender_domain"].nunique(), "unique_senders": g["sender"].nunique(),
            "top_department": g["recipient_department"].mode().iat[0] if not g["recipient_department"].mode().empty else "unknown",
            "sample_subject": g["subject"].iloc[0],
        })
    return pd.DataFrame(rows).sort_values("message_count", ascending=False).reset_index(drop=True)


# =============================================================================
# SECTION 4 — Graph model
# =============================================================================

def build_graph(df: pd.DataFrame, campaign_filter=None) -> nx.Graph:
    g = nx.Graph()
    data = df if campaign_filter is None else df[df["campaign_cluster"] == campaign_filter]
    for _, row in data.iterrows():
        sender, domain, ip = row.get("sender"), row.get("sender_domain"), row.get("sender_ip")
        dept, attach = row.get("recipient_department"), row.get("attachment_sha256")
        if pd.notna(sender):
            g.add_node(sender, type="sender")
        if pd.notna(domain):
            g.add_node(domain, type="domain")
        if pd.notna(ip):
            g.add_node(ip, type="ip")
        if pd.notna(dept):
            g.add_node(dept, type="department")
        attach_node = None
        if pd.notna(attach):
            attach_node = attach[:12] + "…"
            g.add_node(attach_node, type="attachment", full_hash=attach)
        if pd.notna(sender) and pd.notna(domain):
            g.add_edge(sender, domain, relation="sent_from")
        if pd.notna(domain) and pd.notna(ip):
            g.add_edge(domain, ip, relation="resolves_to")
        if pd.notna(sender) and pd.notna(dept):
            if g.has_edge(sender, dept):
                g[sender][dept]["weight"] = g[sender][dept].get("weight", 1) + 1
            else:
                g.add_edge(sender, dept, relation="targeted", weight=1)
        if attach_node and pd.notna(domain):
            g.add_edge(attach_node, domain, relation="delivered_via")
    return g


def infrastructure_reuse_table(df: pd.DataFrame) -> pd.DataFrame:
    clustered = df[df["campaign_cluster"] != -1]
    rows = []
    for col, label in [("sender_domain", "domain"), ("sender_ip", "ip"), ("attachment_sha256", "attachment_hash")]:
        sub = clustered.dropna(subset=[col])
        grouped = sub.groupby(col)["campaign_cluster"].nunique()
        for val, n_campaigns in grouped[grouped > 1].items():
            campaigns = sorted(sub[sub[col] == val]["campaign_cluster"].unique().tolist())
            rows.append({
                "indicator_type": label, "value": val, "campaigns_involved": n_campaigns,
                "campaign_ids": campaigns, "message_count": len(sub[sub[col] == val]),
            })
    return pd.DataFrame(rows).sort_values("campaigns_involved", ascending=False) if rows else pd.DataFrame(
        columns=["indicator_type", "value", "campaigns_involved", "campaign_ids", "message_count"])


def targeting_by_department(df: pd.DataFrame) -> pd.DataFrame:
    clustered = df[df["campaign_cluster"] != -1]
    if clustered.empty:
        return pd.DataFrame()
    return pd.crosstab(clustered["recipient_department"], clustered["campaign_cluster"])


NODE_COLORS = {
    "sender": "#4C9AFF", "domain": "#FF5630", "ip": "#FFAB00",
    "department": "#36B37E", "attachment": "#6554C0",
}


def render_pyvis_graph(g: nx.Graph, height: str = "600px") -> str:
    """Renders the graph to standalone HTML (returned as a string) for
    embedding via st.components.v1.html — this is the interactive graph
    visualization (drag, zoom, hover tooltips)."""
    net = Network(height=height, width="100%", bgcolor="#0e1117", font_color="white", notebook=False, cdn_resources="in_line")
    for node, attrs in g.nodes(data=True):
        ntype = attrs.get("type", "unknown")
        title = f"{ntype}: {node}"
        net.add_node(node, label=str(node)[:22], title=title, color=NODE_COLORS.get(ntype, "#999999"))
    for u, v, attrs in g.edges(data=True):
        net.add_edge(u, v, title=attrs.get("relation", ""), value=attrs.get("weight", 1))
    net.repulsion(node_distance=140, spring_length=120)
    return net.generate_html(notebook=False)


# =============================================================================
# SECTION 5 — STIX 2.1 export
# =============================================================================

def _domain_pattern(domain: str) -> str:
    return f"[domain-name:value = '{domain.replace(chr(39), chr(92)+chr(39))}']"


def _hash_pattern(sha256: str) -> str:
    return f"[file:hashes.'SHA-256' = '{sha256}']"


def export_campaign_bundle(df: pd.DataFrame, campaign_id: int):
    sub = df[df["campaign_cluster"] == campaign_id]
    if sub.empty:
        raise ValueError(f"No messages found for campaign_cluster={campaign_id}")
    objects, indicator_refs = [], []
    for domain in sub["sender_domain"].dropna().unique():
        ind = Indicator(name=f"Sender domain: {domain}", pattern=_domain_pattern(domain),
                         pattern_type="stix", description=f"Sender infrastructure observed in campaign cluster {campaign_id}")
        objects.append(ind)
        indicator_refs.append(ind.id)
    for sha256 in sub["attachment_sha256"].dropna().unique():
        ind = Indicator(name=f"Attachment SHA-256: {sha256[:16]}...", pattern=_hash_pattern(sha256),
                         pattern_type="stix", description=f"Attachment hash observed in campaign cluster {campaign_id}")
        objects.append(ind)
        indicator_refs.append(ind.id)
    grouping = Grouping(
        name=f"MailIntel campaign cluster {campaign_id}",
        description=(f"Locally-clustered phishing campaign: {len(sub)} messages, "
                      f"{sub['sender_domain'].nunique()} distinct sender domains, "
                      f"targeting departments: {', '.join(sorted(sub['recipient_department'].dropna().unique()))}."),
        context="suspicious-activity", object_refs=indicator_refs if indicator_refs else None,
    )
    objects.append(grouping)
    return Bundle(objects=objects, allow_custom=True)


def export_all_campaigns_bundle(df: pd.DataFrame):
    campaign_ids = sorted(c for c in df["campaign_cluster"].unique() if c != -1)
    all_objects = []
    for cid in campaign_ids:
        all_objects.extend(export_campaign_bundle(df, cid).objects)
    return Bundle(objects=all_objects, allow_custom=True)


# =============================================================================
# SECTION 6 — Streamlit UI
# =============================================================================

st.set_page_config(page_title="MailIntel", page_icon="🛡️", layout="wide")

st.title("🛡️ MailIntel — Email Threat-Intelligence Demo")
st.caption(
    "Local, offline-first clustering of mail-flow metadata into tracked phishing campaigns. "
    "No paid APIs, no cloud threat-intel subscriptions — synthetic demo data included."
)

with st.expander("ℹ️ About this demo — scope and honest limitations", expanded=False):
    st.markdown("""
**What this is:** a self-contained demonstration of the core analytical techniques behind
email threat-intelligence platforms — observable normalization, unsupervised campaign
clustering, infrastructure-reuse graph analysis, local reputation heuristics, and STIX export.

**What this is not:** a production mail-flow ingestion pipeline. A real deployment would need
a persistent graph database (Neo4j), a message queue for streaming ingestion, durable storage,
and a proper mail-server/gateway integration (e.g. Postfix milter, Microsoft Graph API,
or MTA-STS log tailing) — none of which fit in a single stateless Streamlit process.

**Clustering trade-off:** this uses DBSCAN over a blended content+infrastructure feature
space rather than k-means, because the number of campaigns is unknown in advance and
irrelevant messages should be left unclustered ("noise") rather than force-fit into a
campaign. The `eps` slider below controls cluster granularity — lower values produce more,
tighter clusters (closer to "one cluster per infrastructure wave"); higher values merge
rotating infrastructure back into fewer, broader campaign families. There is no single
"correct" value — it depends whether your priority is precision or recall for a given
investigation.

**Enrichment is local-only by default:** domain-age (WHOIS) lookups require outbound network
access that hosted demo environments often restrict or rate-limit, so they're **off by
default** and always fail gracefully. TLD reputation and typosquat detection are pure local
computation and always run.
    """)

# ---- Sidebar: data source + clustering controls ----
st.sidebar.header("1. Data source")
data_source = st.sidebar.radio("Mail metadata source", ["Synthetic sample data", "Upload CSV"], index=0)

df_raw = None
if data_source == "Synthetic sample data":
    n_msgs = st.sidebar.slider("Sample size", 60, 500, 220, step=20)
    df_raw = generate_sample_dataset(n_msgs)
else:
    st.sidebar.markdown(f"Required columns:\n`{', '.join(REQUIRED_COLUMNS)}`")
    uploaded = st.sidebar.file_uploader("Upload mail-metadata CSV", type=["csv"])
    if uploaded is not None:
        try:
            raw = pd.read_csv(uploaded)
            df_raw, errors = normalize_uploaded_csv(raw)
            if errors:
                for e in errors:
                    st.sidebar.error(e)
                df_raw = None
            else:
                st.sidebar.success(f"Loaded {len(df_raw)} messages.")
        except Exception as e:
            st.sidebar.error(f"Could not read CSV: {e}")

if df_raw is None:
    st.info("👈 Choose synthetic sample data, or upload a CSV, to get started.")
    st.stop()

st.sidebar.header("2. Clustering parameters")
eps = st.sidebar.slider(
    "DBSCAN eps (cosine distance)", 0.30, 0.95, 0.60, step=0.05,
    help="Lower = more, tighter clusters (splits infra waves apart). Higher = fewer, broader campaign families.",
)
min_samples = st.sidebar.slider("Minimum messages per campaign", 2, 10, 3)

st.sidebar.header("3. Enrichment")
attempt_whois = st.sidebar.checkbox(
    "Attempt live WHOIS domain-age lookups", value=False,
    help="Best-effort only. Often unavailable on hosted demo environments — fails silently and falls back to local heuristics only.",
)

# ---- Run pipeline ----
with st.spinner("Clustering messages into campaigns..."):
    df = cluster_campaigns(df_raw, eps=eps, min_samples=min_samples)

summary = campaign_summary(df)
n_campaigns = df[df["campaign_cluster"] != -1]["campaign_cluster"].nunique()
n_noise = int((df["campaign_cluster"] == -1).sum())

# ---- Top-level metrics ----
c1, c2, c3, c4 = st.columns(4)
c1.metric("Messages ingested", len(df))
c2.metric("Campaigns detected", n_campaigns)
c3.metric("Unclustered (noise)", n_noise)
c4.metric("Unique sender domains", df["sender_domain"].nunique())

tab_campaigns, tab_graph, tab_targeting, tab_enrich, tab_export = st.tabs(
    ["📊 Campaigns", "🕸️ Infrastructure Graph", "🎯 Targeting Trends", "🔍 Domain Enrichment", "📤 STIX Export"]
)

# ---- Tab: Campaigns ----
with tab_campaigns:
    st.subheader("Detected campaigns")
    if summary.empty:
        st.warning("No campaigns detected with current parameters — try lowering `eps` or `min_samples`.")
    else:
        st.dataframe(summary, use_container_width=True, hide_index=True)

        st.subheader("Campaign timeline")
        timeline_df = df[df["campaign_cluster"] != -1].copy()
        timeline_df["date"] = pd.to_datetime(timeline_df["timestamp"]).dt.date
        daily = timeline_df.groupby(["date", "campaign_cluster"]).size().reset_index(name="messages")
        pivot = daily.pivot(index="date", columns="campaign_cluster", values="messages").fillna(0)
        st.line_chart(pivot)

        st.subheader("Inspect a campaign")
        cid = st.selectbox("Campaign cluster", summary["campaign_cluster"].tolist())
        sub = df[df["campaign_cluster"] == cid]
        st.dataframe(
            sub[["message_id", "timestamp", "sender", "sender_domain", "recipient_department", "subject", "attachment_name"]],
            use_container_width=True, hide_index=True,
        )

# ---- Tab: Graph ----
with tab_graph:
    st.subheader("Sender ↔ Domain ↔ Attachment ↔ Department graph")
    st.caption("🔵 sender · 🔴 domain · 🟠 IP · 🟢 department · 🟣 attachment. Drag nodes, scroll to zoom, hover for details.")
    scope = st.radio("Graph scope", ["All campaigns", "Single campaign"], horizontal=True)
    if scope == "Single campaign" and not summary.empty:
        gcid = st.selectbox("Campaign", summary["campaign_cluster"].tolist(), key="graph_campaign_select")
        g = build_graph(df, campaign_filter=gcid)
    else:
        g = build_graph(df[df["campaign_cluster"] != -1]) if n_campaigns > 0 else nx.Graph()

    if g.number_of_nodes() == 0:
        st.info("No graph to display for current selection.")
    elif not _HAVE_PYVIS:
        st.error("pyvis is not installed — cannot render interactive graph.")
    else:
        html = render_pyvis_graph(g)
        st.components.v1.html(html, height=620, scrolling=True)

    st.subheader("Infrastructure reuse across campaigns")
    st.caption("Domains, IPs, or attachment hashes seen in more than one detected campaign — the strongest signal of shared threat-actor infrastructure.")
    reuse = infrastructure_reuse_table(df)
    if reuse.empty:
        st.info("No cross-campaign infrastructure reuse detected with current parameters.")
    else:
        st.dataframe(reuse, use_container_width=True, hide_index=True)

# ---- Tab: Targeting ----
with tab_targeting:
    st.subheader("Targeting by department")
    matrix = targeting_by_department(df)
    if matrix.empty:
        st.info("No clustered campaigns to analyze.")
    else:
        st.bar_chart(matrix)
        st.dataframe(matrix, use_container_width=True)

    st.subheader("Department exposure summary")
    dept_counts = df[df["campaign_cluster"] != -1]["recipient_department"].value_counts()
    st.bar_chart(dept_counts)

# ---- Tab: Enrichment ----
with tab_enrich:
    st.subheader("Local domain-reputation heuristics")
    st.caption(
        "TLD reputation and typosquat/entropy scoring run locally, always. "
        f"WHOIS domain-age is {'attempted best-effort' if attempt_whois else 'skipped (enable in sidebar)'}."
    )
    unique_domains = tuple(sorted(df["sender_domain"].dropna().unique()))
    with st.spinner("Scoring domains..."):
        scores = score_dataframe_cached(unique_domains, attempt_whois)

    enrich_rows = []
    for d, sig in scores.items():
        enrich_rows.append({
            "domain": sig.domain, "risk_score": sig.risk_score,
            "suspicious_tld": sig.tld_suspicious, "typosquat_brand": sig.typosquat_brand or "—",
            "hostname_entropy": sig.hostname_entropy, "whois_status": sig.whois_status,
            "whois_age_days": sig.whois_age_days if sig.whois_age_days is not None else "—",
            "reasons": "; ".join(sig.risk_reasons) if sig.risk_reasons else "—",
        })
    enrich_df = pd.DataFrame(enrich_rows).sort_values("risk_score", ascending=False)
    st.dataframe(enrich_df, use_container_width=True, hide_index=True)

    if attempt_whois and (enrich_df["whois_status"] == "failed").all():
        st.warning(
            "All WHOIS lookups failed — this is expected on many hosted environments "
            "(outbound network restrictions/rate limits). Local heuristics above are unaffected."
        )

# ---- Tab: STIX Export ----
with tab_export:
    st.subheader("STIX 2.1 export for SIEM/SOAR")
    if not _HAVE_STIX:
        st.error("stix2 is not installed — cannot generate export.")
    elif summary.empty:
        st.info("No campaigns detected to export.")
    else:
        export_scope = st.radio("Export scope", ["All detected campaigns", "Single campaign"], horizontal=True)
        try:
            if export_scope == "Single campaign":
                ecid = st.selectbox("Campaign to export", summary["campaign_cluster"].tolist(), key="export_campaign_select")
                bundle = export_campaign_bundle(df, ecid)
                fname = f"mailintel_campaign_{ecid}.stix.json"
            else:
                bundle = export_all_campaigns_bundle(df)
                fname = "mailintel_all_campaigns.stix.json"

            bundle_json = bundle.serialize(pretty=True)
            n_objects = len(json.loads(bundle_json)["objects"])
            st.success(f"Generated STIX bundle with {n_objects} objects.")
            st.download_button("⬇️ Download STIX bundle (.json)", data=bundle_json, file_name=fname, mime="application/json")
            with st.expander("Preview bundle JSON"):
                st.code(bundle_json, language="json")
        except Exception as e:
            st.error(f"Export failed: {e}")

st.divider()
st.caption(
    "MailIntel demo · Runs fully offline except for optional best-effort WHOIS lookups · "
    "No paid threat-intel subscriptions or API keys used · Built with Streamlit, scikit-learn, NetworkX, PyVis, and stix2."
)