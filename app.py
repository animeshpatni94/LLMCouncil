"""
app.py — Streamlit UI for the LLM Council.

Run:  streamlit run app.py

The app always uses the OWNER's Groq key (from Streamlit secrets / env) — end users never enter
a key. The whole council process is shown live (Stage-1 answers, Stage-2 anonymized peer review
+ parse-failure rate, Stage-3 chairman answer pinned on top), with optional web-search grounding
and SQLite-backed history. When the shared key is rate-limited (HTTP 429), users see a polished
"get in touch for more usage" card instead of a raw error.
"""

from __future__ import annotations

import os
import streamlit as st

import council
from council import MODELS, PRESETS, PROVIDERS, CHAIRMAN_KEY, DEFAULT_PRESET
from storage import get_storage

st.set_page_config(page_title="LLM Council", page_icon="🏛️", layout="wide",
                   initial_sidebar_state="expanded")

# ---- Owner-supplied keys only: bridge Streamlit secrets -> env (users never enter a key). ----
for _k in (m["api_key_env"] for m in PROVIDERS.values()):
    try:
        if _k in st.secrets and st.secrets[_k]:
            os.environ.setdefault(_k, str(st.secrets[_k]))
    except Exception:
        pass

# Snappier interactive failure than the eval default (this only affects the app process).
council.MAX_RETRIES = 4
council.BACKOFF_CAP = 18.0

# ============================ Owner / contact configuration ==================================
CONTACT_NAME = "Animesh Patni"
CONTACT_LINKEDIN = "https://www.linkedin.com/in/animeshpatni94"

DB_PATH = os.environ.get("COUNCIL_DB", "council.db")
ALL_KEYS = list(MODELS.keys())

PRESET_LABEL = {"diverse": "Diverse", "homogeneous": "Homogeneous", "custom": "Custom"}
PRESET_INFO = {
    "diverse": "3 distinct model lineages — OpenAI, Qwen, Meta. The headline council.",
    "homogeneous": "3 Llama variants (one lineage). The control arm for the diversity experiment.",
    "custom": "Hand-pick any members and chairman yourself.",
}
EXAMPLES = [
    "What is the latest stable version of Python?",
    "Explain the difference between TCP and UDP in simple terms.",
    "A bakery made 200 cookies and sold 75 then 60. How many are left?",
]

LINKEDIN_SVG = ('<svg width="17" height="17" viewBox="0 0 24 24" fill="#ffffff"><path d="M20.45 '
                '20.45h-3.56v-5.57c0-1.33-.03-3.04-1.85-3.04-1.86 0-2.14 1.45-2.14 2.94v5.67H9.34V9h3.42'
                'v1.56h.05c.48-.9 1.64-1.85 3.37-1.85 3.6 0 4.27 2.37 4.27 5.45v6.29zM5.34 7.43a2.07 '
                '2.07 0 1 1 0-4.14 2.07 2.07 0 0 1 0 4.14zM7.12 20.45H3.56V9h3.56v11.45zM22.22 0H1.77C.8 '
                '0 0 .78 0 1.73v20.54C0 23.22.8 24 1.77 24h20.45c.98 0 1.78-.78 1.78-1.73V1.73C24 .78 '
                '23.2 0 22.22 0z"/></svg>')
CLOCK_SVG = ('<svg width="38" height="38" viewBox="0 0 24 24" fill="none" stroke="#4f46e5" '
             'stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">'
             '<circle cx="12" cy="12" r="9"/><path d="M12 7.5V12l3 1.8"/></svg>')
# Brand glyph — a stylized council chamber / colonnade, in white on the gradient mark.
BRAND_SVG = ('<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#ffffff" '
             'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">'
             '<path d="M3.2 9.3 12 4l8.8 5.3"/><path d="M5.5 10.2v6.6M9.8 10.2v6.6M14.2 10.2v6.6'
             'M18.5 10.2v6.6"/><path d="M4 17.4h16"/><path d="M3.4 20.2h17.2"/></svg>')
# Small sparkle for the chairman eyebrow (synthesis).
SPARK_SVG = ('<svg width="13" height="13" viewBox="0 0 24 24" fill="#4f46e5">'
             '<path d="M12 2l1.9 5.6L19.5 9.5 13.9 11.4 12 17l-1.9-5.6L4.5 9.5l5.6-1.9z"/>'
             '<path d="M19 14l.9 2.6L22.5 17.5 19.9 18.4 19 21l-.9-2.6L15.5 17.5l2.6-.9z" opacity=".55"/></svg>')
# Info glyph for the AI-generated-content disclaimer.
INFO_SVG = ('<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#8a8c9b" '
            'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
            '<circle cx="12" cy="12" r="9"/><path d="M12 11v5"/><path d="M12 7.5h.01"/></svg>')

# Shared disclaimer copy — one source of truth so the header note and footer never drift apart.
DISCLAIMER_TEXT = ("Responses are AI-generated, may be inaccurate or incomplete, and are provided "
                   "for informational purposes only — not professional (medical, legal, or "
                   "financial) advice. Verify anything important independently.")


@st.cache_resource
def _storage():
    return get_storage(DB_PATH)


storage = _storage()


def label(k: str) -> str:
    cfg = MODELS.get(k, {})
    return "%s · %s" % (cfg.get("label", k), cfg.get("family", "?"))


# =============================================================================================
# Styling
# =============================================================================================
def inject_css():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;450;500;600;700&display=swap');

        /* ============================ DESIGN TOKENS ============================ */
        :root{
          /* neutrals */
          --bg:#ffffff; --surface:#ffffff; --surface-2:#fbfbfd; --sunken:#f6f7f9;
          --border:#ededf1; --border-2:#e4e5ea; --border-strong:#d6d7df;
          --ink:#15161c; --ink-2:#54566a; --ink-3:#8a8c9b;
          /* accent (indigo) */
          --accent:#4f46e5; --accent-600:#4338ca; --accent-700:#3730a3;
          --accent-bg:#eef2ff; --accent-bg-2:#f5f5ff; --accent-border:#e0e7ff;
          /* status */
          --success:#12b76a; --success-bg:#ecfdf3; --success-border:#bbf3d6;
          --danger:#e5484d; --danger-bg:#fef3f2; --warn:#d98a04; --warn-bg:#fff8eb;
          /* radius */
          --r-sm:8px; --r-md:12px; --r-lg:16px; --r-xl:20px; --pill:999px;
          /* layered shadows (light from above) */
          --sh-xs:0 1px 2px rgba(20,22,45,.05);
          --sh-sm:0 1px 2px rgba(20,22,45,.05), 0 2px 4px rgba(20,22,45,.04);
          --sh-md:0 1px 2px rgba(20,22,45,.05), 0 4px 8px rgba(20,22,45,.05), 0 10px 20px rgba(20,22,45,.05);
          --sh-lg:0 2px 4px rgba(20,22,45,.05), 0 8px 16px rgba(20,22,45,.06), 0 22px 44px rgba(20,22,45,.10);
          --sh-accent:0 2px 6px rgba(79,70,229,.16), 0 14px 32px rgba(79,70,229,.18);
          /* motion */
          --dur-1:110ms; --dur-2:160ms; --dur-3:230ms; --dur-4:330ms;
          --eo:cubic-bezier(0,0,.2,1); --ei:cubic-bezier(.4,0,1,1); --eio:cubic-bezier(.4,0,.2,1);
          --focus-ring:0 0 0 2px #fff, 0 0 0 4px var(--accent);
        }

        /* ============================ BASE ============================ */
        html, body, [data-testid="stAppViewContainer"], [data-testid="stSidebar"], button, input, textarea, select
            { font-family:'Inter', system-ui, -apple-system, sans-serif; }
        body, [data-testid="stAppViewContainer"]{ color:var(--ink); }
        #MainMenu, [data-testid="stToolbar"], [data-testid="stDecoration"], footer { visibility:hidden; }
        [data-testid="stHeader"]{ background:transparent; }
        [data-testid="stMainBlockContainer"], .block-container
            { max-width:1060px; padding-top:1.6rem; padding-bottom:4rem; }
        [data-testid="stAppViewContainer"]{
            background:
              radial-gradient(1200px 520px at 82% -8%, rgba(79,70,229,.05), transparent 60%),
              radial-gradient(900px 460px at -6% -6%, rgba(79,70,229,.035), transparent 55%),
              var(--bg);
        }
        h1,h2,h3,h4,h5,h6{ color:var(--ink); letter-spacing:-.01em; }
        a{ color:var(--accent-600); }
        ::selection{ background:rgba(79,70,229,.16); }

        /* focus: accessible + on-brand (keyboard only) */
        :where(a,button,input,select,textarea,[tabindex],[role="tab"],[role="checkbox"]):focus-visible{
            outline:none !important; box-shadow:var(--focus-ring) !important; border-radius:var(--r-sm);
        }

        /* ============================ KEYFRAMES ============================ */
        @keyframes fadeIn{ from{opacity:0} to{opacity:1} }
        @keyframes fadeUp{ from{opacity:0; transform:translateY(10px)} to{opacity:1; transform:none} }
        @keyframes scaleIn{ from{opacity:0; transform:scale(.97)} to{opacity:1; transform:none} }
        @keyframes shimmer{ from{background-position:-150% 0} to{background-position:150% 0} }
        @keyframes pulseDot{ 0%{box-shadow:0 0 0 0 rgba(18,183,106,.45)} 70%{box-shadow:0 0 0 6px rgba(18,183,106,0)} 100%{box-shadow:0 0 0 0 rgba(18,183,106,0)} }
        @keyframes subtleGlow{ 0%,100%{box-shadow:var(--sh-sm), 0 0 8px rgba(79,70,229,.08)}
            50%{box-shadow:var(--sh-sm), 0 0 16px rgba(79,70,229,.12)} }

        /* ============================ SIDEBAR ============================ */
        [data-testid="stSidebar"]{ background:var(--surface-2); border-right:1px solid var(--border); }
        [data-testid="stSidebar"] .block-container{ padding-top:1.5rem; }

        /* ============================ CARDS / CONTAINERS ============================ */
        [data-testid="stVerticalBlockBorderWrapper"]{
            border-radius:var(--r-lg); border-color:var(--border) !important;
            background:var(--surface); box-shadow:var(--sh-sm);
            animation:fadeIn var(--dur-3) var(--eo) both;
            transition:box-shadow var(--dur-3) var(--eo), border-color var(--dur-3) var(--eo);
        }
        [data-testid="stVerticalBlockBorderWrapper"]:hover{ box-shadow:var(--sh-md); }
        /* hero (chairman) card — the one answer that matters reads as the hero */
        [data-testid="stVerticalBlockBorderWrapper"]:has(.hero-label){
            border-color:var(--accent-border) !important; box-shadow:var(--sh-md);
            background:linear-gradient(180deg,#fcfcff 0%, #f6f6ff 100%);
            animation:fadeUp var(--dur-4) var(--eo) both;
        }
        [data-testid="stVerticalBlockBorderWrapper"]:has(.hero-label):hover{ box-shadow:var(--sh-lg); }
        [data-testid="stVerticalBlockBorderWrapper"]:has(.hero-label) [data-testid="stMarkdownContainer"] p{
            font-size:15.5px; line-height:1.65; }

        /* ============================ METRICS ============================ */
        [data-testid="stMetric"]{
            background:var(--surface); border:1px solid var(--border); border-radius:var(--r-md);
            padding:12px 16px; box-shadow:var(--sh-xs);
            transition:transform var(--dur-2) var(--eo), box-shadow var(--dur-2) var(--eo), border-color var(--dur-2) var(--eo);
        }
        [data-testid="stMetric"]:hover{ transform:translateY(-2px); box-shadow:var(--sh-md); border-color:var(--border-strong); }
        [data-testid="stMetricLabel"]{ color:var(--ink-3); font-size:11px !important; font-weight:600 !important;
            text-transform:uppercase; letter-spacing:.5px; }
        [data-testid="stMetricValue"]{ color:var(--ink); font-weight:700 !important; letter-spacing:-.02em; }

        /* ============================ EXPANDERS ============================ */
        [data-testid="stExpander"]{ border:1px solid var(--border); border-radius:var(--r-md);
            background:var(--surface); box-shadow:var(--sh-xs); overflow:hidden;
            transition:box-shadow var(--dur-2) var(--eo), border-color var(--dur-2) var(--eo); }
        [data-testid="stExpander"]:hover{ box-shadow:var(--sh-sm); border-color:var(--border-strong); }
        [data-testid="stExpander"] summary{ transition:background-color var(--dur-2) var(--eo); border-radius:var(--r-md); }
        [data-testid="stExpander"] summary:hover{ background:var(--sunken); }
        [data-testid="stExpander"] summary svg{ transition:transform var(--dur-3) var(--eio); }

        /* ============================ BUTTONS (example cards) ============================ */
        .stButton button{
            position:relative; border-radius:var(--r-md); border:1px solid var(--border-2);
            background:var(--surface); color:var(--ink); font-weight:550; box-shadow:var(--sh-xs);
            text-align:left; padding:14px 30px 14px 16px; line-height:1.45; height:100%;
            transition:transform var(--dur-2) var(--eo), box-shadow var(--dur-2) var(--eo),
                       border-color var(--dur-2) var(--eo), color var(--dur-2) var(--eo);
        }
        .stButton button:hover{
            border-color:var(--accent); color:var(--accent-700);
            box-shadow:var(--sh-md); transform:translateY(-2px);
        }
        .stButton button:active{ transform:scale(.98); box-shadow:var(--sh-sm); }
        .stButton button p{ font-weight:550; }
        .stButton button::after{ content:"→"; position:absolute; right:13px; bottom:11px; color:var(--accent);
            font-weight:700; opacity:0; transform:translateX(-4px);
            transition:opacity var(--dur-2) var(--eo), transform var(--dur-2) var(--eo); }
        .stButton button:hover::after{ opacity:1; transform:translateX(0); }

        /* ============================ INPUTS / SELECTS ============================ */
        [data-baseweb="select"] > div, [data-baseweb="input"] > div, .stTextInput input{
            border-radius:var(--r-md) !important; border-color:var(--border-2) !important;
            transition:border-color var(--dur-2) var(--eo), box-shadow var(--dur-2) var(--eo) !important;
        }
        [data-baseweb="select"] > div:hover{ border-color:var(--border-strong) !important; }
        [data-baseweb="select"] > div:focus-within{ border-color:var(--accent) !important;
            box-shadow:0 0 0 3px var(--accent-bg) !important; }
        /* multiselect tags */
        [data-baseweb="tag"]{ border-radius:var(--r-sm) !important; background:var(--accent) !important;
            font-weight:600 !important; }

        /* ============================ CHAT INPUT ============================ */
        [data-testid="stChatInput"]{
            border-radius:var(--r-lg) !important; border:1px solid var(--border-2) !important;
            background:var(--surface) !important; box-shadow:var(--sh-sm);
            transition:border-color var(--dur-2) var(--eo), box-shadow var(--dur-2) var(--eo),
                       background-color var(--dur-2) var(--eo);
        }
        [data-testid="stChatInput"]:focus-within{ border-color:var(--accent) !important;
            box-shadow:var(--sh-md), 0 0 0 4px var(--accent-bg) !important; }
        /* Highlight chat input when conversation is active — guides followup awareness */
        body.has-conversation [data-testid="stChatInput"]{
            border-color:var(--accent-border) !important; background:var(--accent-bg-2) !important;
            animation:subtleGlow 3s var(--eio) infinite;
        }
        [data-testid="stChatInputSubmitButton"]{ color:var(--accent) !important;
            transition:transform var(--dur-1) var(--eo); }
        [data-testid="stChatInputSubmitButton"]:hover{ transform:scale(1.12); }
        [data-testid="stChatInputSubmitButton"]:active{ transform:scale(.92); }

        /* Conversation status banner — prominent cue for followups */
        .convo-banner{ display:flex; align-items:center; justify-content:space-between; gap:16px;
            background:linear-gradient(135deg, var(--accent-bg-2) 0%, var(--surface) 100%);
            border:1px solid var(--accent-border); border-radius:var(--r-md);
            padding:12px 16px; margin-bottom:16px;
            animation:fadeUp var(--dur-3) var(--eo) both;
            box-shadow:0 0 0 1px var(--accent-border), var(--sh-xs);
        }
        .convo-banner-left{ display:flex; align-items:center; gap:10px; flex:1; }
        .convo-badge{ font-size:10px; font-weight:700; text-transform:uppercase; letter-spacing:.5px;
            color:var(--accent); background:white; padding:3px 8px; border-radius:var(--pill);
            flex:none; }
        .convo-text{ font-size:13px; color:var(--ink-2); font-weight:500; }
        .convo-text b{ color:var(--ink); font-weight:600; }

        /* ============================ TABS ============================ */
        [data-testid="stTabs"] button[role="tab"]{
            font-weight:600; color:var(--ink-3); transition:color var(--dur-2) var(--eo); }
        [data-testid="stTabs"] button[role="tab"]:hover{ color:var(--ink-2); }
        [data-testid="stTabs"] button[role="tab"][aria-selected="true"]{ color:var(--accent); }
        [data-testid="stTabs"] [data-baseweb="tab-highlight"]{ background:var(--accent) !important; }

        /* ============================ ALERTS / STATUS ============================ */
        [data-testid="stAlert"], [data-testid="stNotification"]{
            border-radius:var(--r-md); box-shadow:var(--sh-xs); border:1px solid var(--border);
            animation:fadeUp var(--dur-3) var(--eo) both; }
        [data-testid="stStatus"]{ border-radius:var(--r-md) !important; box-shadow:var(--sh-sm); }
        [data-testid="stToast"]{ border-radius:var(--r-md); box-shadow:var(--sh-lg); }
        [data-testid="stCaptionContainer"]{ color:var(--ink-3); }

        /* ============================ HEADER ============================ */
        .app-header{ display:flex; gap:15px; align-items:center; padding:0 2px 14px;
            animation:fadeUp var(--dur-4) var(--eo) both; }
        .brand{ width:46px; height:46px; border-radius:14px; flex:none;
            background:linear-gradient(155deg,#6366f1 0%,#4f46e5 55%,#4338ca 100%);
            display:flex; align-items:center; justify-content:center;
            box-shadow:var(--sh-accent), inset 0 1px 0 rgba(255,255,255,.30);
            transition:transform var(--dur-3) var(--eo), box-shadow var(--dur-3) var(--eo); }
        .brand:hover{ transform:translateY(-2px) rotate(-2deg); }
        .app-title{ font-size:24px; font-weight:700; line-height:1.1; color:var(--ink); letter-spacing:-.02em;
            display:flex; align-items:center; gap:9px; }
        .app-sub{ font-size:13.5px; color:var(--ink-2); margin-top:4px; max-width:680px; line-height:1.55; }
        .badge{ font-size:10px; font-weight:700; color:var(--accent-700); background:var(--accent-bg);
            border:1px solid var(--accent-border); padding:2px 8px; border-radius:var(--pill);
            text-transform:uppercase; letter-spacing:.5px; }

        /* ============================ TEXT HELPERS ============================ */
        .sec-label{ font-size:11px; font-weight:700; text-transform:uppercase; letter-spacing:.8px;
            color:var(--ink-3); margin:18px 0 6px; }
        .sec-label:first-child{ margin-top:0; }
        .hero-label, .eyebrow{ font-size:11.5px; font-weight:700; text-transform:uppercase; letter-spacing:.7px;
            color:var(--accent); margin-bottom:6px; display:inline-flex; align-items:center; gap:7px; }
        .muted{ color:var(--ink-2); font-size:13px; }
        .svc{ font-size:12px; color:var(--ink-2); display:flex; align-items:center; gap:8px; margin-top:8px;
            font-weight:500; }
        .dot{ width:9px; height:9px; border-radius:50%; flex:none; }
        .dot-on{ background:var(--success); animation:pulseDot 2.2s var(--eio) infinite; }
        .dot-off{ background:var(--border-strong); }

        /* section heads with number chip */
        .stage-head{ display:flex; align-items:center; gap:11px; margin:22px 0 10px; }
        .stage-num{ width:26px; height:26px; border-radius:9px; flex:none; font-size:12px; font-weight:700;
            color:var(--accent-700); background:var(--accent-bg); border:1px solid var(--accent-border);
            display:flex; align-items:center; justify-content:center; }
        .stage-tt{ font-size:15px; font-weight:650; color:var(--ink); letter-spacing:-.01em; }
        .stage-tt small{ color:var(--ink-3); font-weight:500; letter-spacing:0; }

        /* question prompt card */
        .q-card{ position:relative; border:1px solid var(--border-2); border-left:3px solid var(--accent);
            background:linear-gradient(180deg,var(--surface),var(--surface-2));
            border-radius:var(--r-md); padding:14px 16px 14px 18px; color:var(--ink); font-size:15px;
            line-height:1.5; box-shadow:var(--sh-xs); animation:fadeUp var(--dur-3) var(--eo) both; }
        .q-card .q-eyebrow{ font-size:10.5px; font-weight:700; text-transform:uppercase; letter-spacing:.6px;
            color:var(--ink-3); margin-bottom:4px; }
        /* prior-turn (followup) question card — muted vs the active question, with an accent eyebrow */
        .q-card.q-followup{ border-left-color:var(--border-strong); background:var(--surface-2); }
        .q-card.q-followup .q-eyebrow{ color:var(--accent); }

        /* borda ranking chips */
        .rank-row{ display:flex; flex-wrap:wrap; align-items:center; gap:8px; margin:2px 0 4px; }
        .rank-lead{ font-size:12px; font-weight:600; color:var(--ink-2); margin-right:2px; }
        .rank-chip{ display:inline-flex; align-items:center; gap:7px; background:var(--surface);
            border:1px solid var(--border-2); border-radius:var(--pill); padding:4px 11px 4px 4px;
            font-size:12.5px; font-weight:550; color:var(--ink-2); box-shadow:var(--sh-xs); }
        .rank-chip b{ color:var(--ink); font-weight:650; }
        .rank-chip .rk{ width:20px; height:20px; border-radius:var(--pill); font-size:11px; font-weight:700;
            display:flex; align-items:center; justify-content:center; background:var(--sunken); color:var(--ink-2); }
        .rank-chip:first-of-type{ border-color:var(--accent-border); background:var(--accent-bg-2); }
        .rank-chip:first-of-type .rk{ background:var(--accent); color:#fff; }

        /* custom stage-2 table */
        .s2{ width:100%; border-collapse:separate; border-spacing:0; font-size:13px;
            border:1px solid var(--border); border-radius:var(--r-md); overflow:hidden; box-shadow:var(--sh-xs); }
        .s2 th{ text-align:left; font-size:10.5px; font-weight:700; text-transform:uppercase; letter-spacing:.5px;
            color:var(--ink-3); background:var(--surface-2); padding:9px 14px; border-bottom:1px solid var(--border); }
        .s2 td{ padding:10px 14px; border-bottom:1px solid var(--border); color:var(--ink-2); vertical-align:middle; }
        .s2 tr:last-child td{ border-bottom:none; }
        .s2 tr td:first-child{ color:var(--ink); font-weight:600; }
        .s2 tbody tr{ transition:background-color var(--dur-1) var(--eo); }
        .s2 tbody tr:hover{ background:var(--sunken); }
        .s2 .mono{ font-variant-numeric:tabular-nums; color:var(--ink-3); }
        .pill-ok,.pill-fail{ display:inline-block; font-size:10.5px; font-weight:700; padding:2px 8px;
            border-radius:var(--pill); letter-spacing:.3px; }
        .pill-ok{ color:#067647; background:var(--success-bg); border:1px solid var(--success-border); }
        .pill-fail{ color:#b42318; background:var(--danger-bg); border:1px solid #fecdca; }

        /* skeleton shimmer for loading states */
        .skel{ height:46px; border-radius:var(--r-md); margin:8px 0;
            background:linear-gradient(90deg,#eef0f3 25%,#f7f8fa 37%,#eef0f3 63%);
            background-size:300% 100%; animation:shimmer 1.5s linear infinite; }

        /* ============================ CONTACT CARD ============================ */
        .contact-card{ border:1px solid var(--accent-border);
            background:radial-gradient(120% 120% at 50% -20%, #f3f4ff 0%, var(--surface) 70%);
            border-radius:var(--r-xl); padding:32px 26px; text-align:center;
            box-shadow:var(--sh-md); animation:scaleIn var(--dur-4) var(--eo) both; }
        .cc-ic{ display:flex; justify-content:center; margin-bottom:8px; }
        .cc-title{ font-size:18px; font-weight:700; color:#1e1b4b; margin-bottom:7px; letter-spacing:-.01em; }
        .cc-body{ font-size:13.5px; color:var(--ink-2); max-width:560px; margin:0 auto 20px; line-height:1.65; }
        .cc-btn{ display:inline-flex; align-items:center; gap:9px; background:#0a66c2; color:#fff !important;
            font-weight:600; font-size:14px; padding:12px 22px; border-radius:var(--r-md); text-decoration:none;
            box-shadow:0 1px 2px rgba(10,102,194,.3), 0 8px 18px rgba(10,102,194,.22);
            transition:transform var(--dur-2) var(--eo), box-shadow var(--dur-2) var(--eo), background var(--dur-2) var(--eo); }
        .cc-btn:hover{ background:#0958a8; transform:translateY(-2px);
            box-shadow:0 2px 4px rgba(10,102,194,.3), 0 14px 26px rgba(10,102,194,.3); }
        .cc-btn:active{ transform:scale(.98); }
        /* specific rate-limit reason shown inside the contact card (e.g. 'Daily quota reached…') */
        .cc-note{ max-width:540px; margin:-6px auto 20px; padding:10px 14px; font-size:12.5px;
            line-height:1.55; color:var(--ink-2); background:var(--surface-2);
            border:1px solid var(--border-2); border-radius:var(--r-md); text-align:left; }

        /* ============================ AI DISCLAIMER ============================ */
        .ai-note{ display:flex; align-items:flex-start; gap:9px; margin:0 2px 20px;
            padding:10px 14px; border:1px solid var(--border-2); border-radius:var(--r-md);
            background:var(--surface-2); color:var(--ink-2); font-size:12px; line-height:1.55;
            box-shadow:var(--sh-xs); animation:fadeIn var(--dur-3) var(--eo) both; }
        .ai-note svg{ flex:none; margin-top:1px; }

        /* ============================ FOOTER ============================ */
        .footer{ margin-top:38px; padding-top:18px; border-top:1px solid var(--border); text-align:center;
            color:var(--ink-3); font-size:12px; }
        .footer-disc{ max-width:700px; margin:0 auto 12px; color:var(--ink-3);
            font-size:11.5px; line-height:1.55; }
        .footer a{ color:var(--accent-600); text-decoration:none; font-weight:600;
            transition:color var(--dur-1) var(--eo); }
        .footer a:hover{ color:var(--accent-700); text-decoration:underline; text-underline-offset:3px; }

        /* ============================ REDUCED MOTION ============================ */
        @media (prefers-reduced-motion:reduce){
          *,*::before,*::after{ animation-duration:.01ms !important; animation-iteration-count:1 !important;
            transition-duration:.01ms !important; scroll-behavior:auto !important; }
          .brand:hover,[data-testid="stMetric"]:hover,.stButton button:hover,
          [data-testid="stVerticalBlockBorderWrapper"]:hover,.cc-btn:hover{ transform:none; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_contact_card(container, kind: str = "rate_limit", note: str = ""):
    if kind == "unavailable":
        title = "The council is offline right now"
        body = ("It isn't connected to an active model key at the moment. Please check back "
                "shortly — or reach out and I'll get it running for you.")
    else:
        title = "You've reached the shared usage limit"
        body = ("This app runs on a shared Groq free-tier key that's temporarily rate-limited. "
                "For higher limits or your own dedicated deployment, let's connect.")
    note_html = ('<div class="cc-note">%s</div>' % _esc(note)) if note else ""
    with container:
        st.markdown(
            '<div class="contact-card"><div class="cc-ic">%s</div>'
            '<div class="cc-title">%s</div><div class="cc-body">%s</div>%s'
            '<a class="cc-btn" href="%s" target="_blank" rel="noopener">%s'
            '<span>Connect with %s</span></a></div>'
            % (CLOCK_SVG, title, body, note_html, CONTACT_LINKEDIN, LINKEDIN_SVG, CONTACT_NAME),
            unsafe_allow_html=True,
        )


# =============================================================================================
# Normalized "view" — one render path for both live runs and DB history
# =============================================================================================
def view_from_result(res: "council.CouncilResult") -> dict:
    return {
        "question": res.question, "preset": res.preset,
        "chairman_label": MODELS.get(res.chairman_key, {}).get("label", res.chairman_key),
        "search_enabled": res.search_enabled, "search_results": res.search_results,
        "final_answer": res.final_answer, "chairman_ok": res.chairman_ok,
        "chairman_error": res.chairman_error, "chairman_latency": res.chairman_latency,
        "stage1": [vars(a) for a in res.stage1], "stage2": [vars(r) for r in res.stage2],
        "combined": [(MODELS.get(mk, {}).get("label", mk), sc) for mk, sc in res.combined_ranking],
        "created_at": res.finished_at,
    }


def view_from_db(run: dict) -> dict:
    k2l = {k: MODELS.get(k, {}).get("label", k) for k in ALL_KEYS}
    return {
        "question": run["question"], "preset": run.get("preset"),
        "chairman_label": k2l.get(run.get("chairman"), run.get("chairman")),
        "search_enabled": bool(run.get("search_enabled")), "search_results": run.get("search_results", []),
        "final_answer": run.get("final_answer", ""), "chairman_ok": bool(run.get("chairman_ok")),
        "chairman_error": run.get("chairman_error"), "chairman_latency": run.get("chairman_latency"),
        "stage1": run.get("stage1", []), "stage2": run.get("stage2", []),
        "combined": [(k2l.get(mk, mk), sc) for mk, sc in run.get("combined_ranking", [])],
        "created_at": run.get("created_at"),
    }


# =============================================================================================
# Renderers
# =============================================================================================
def stage_head(num: str, title: str, sub: str = ""):
    sub_html = " <small>· %s</small>" % sub if sub else ""
    st.markdown(
        '<div class="stage-head"><div class="stage-num">%s</div>'
        '<div class="stage-tt">%s%s</div></div>' % (num, title, sub_html),
        unsafe_allow_html=True,
    )


def render_final(container, view: dict):
    # rate-limited chairman -> show the friendly contact card instead of a raw error
    if not view.get("chairman_ok") and council.is_rate_limit_error(view.get("chairman_error")):
        render_contact_card(container, "rate_limit")
        return
    with container:
        with st.container(border=True):
            st.markdown('<div class="hero-label">%s Chairman&#39;s final answer</div>' % SPARK_SVG,
                        unsafe_allow_html=True)
            if view.get("chairman_ok"):
                st.markdown(view["final_answer"] or "_(empty)_")
                st.caption("Synthesized by %s · %.1fs" %
                           (view["chairman_label"], view.get("chairman_latency") or 0.0))
            else:
                st.error("Chairman synthesis failed: %s" % (view.get("chairman_error") or "unknown"))


def render_search(container, view: dict):
    if not view.get("search_enabled"):
        return
    results = view.get("search_results") or []
    with container.expander("Web-search context used (%d results)" % len(results), expanded=False):
        if not results:
            st.caption("No results / search failed — the council ran ungrounded.")
        for i, r in enumerate(results, 1):
            st.markdown("**[%d] [%s](%s)**" % (i, r.get("title", "(no title)"), r.get("url", "#")))
            st.caption(r.get("snippet", ""))


def render_stage1(container, view: dict):
    answers = view.get("stage1", [])
    with container:
        stage_head("1", "Independent answers",
                   "%d members" % len(answers) if answers else "council answering")
        if not answers:
            st.markdown('<div class="skel"></div><div class="skel"></div><div class="skel"></div>',
                        unsafe_allow_html=True)
            return
        for a in answers:
            ok = a.get("ok")
            meta = ("%.1fs · %d→%d tok" % (a.get("latency") or 0, a.get("prompt_tokens") or 0,
                                           a.get("completion_tokens") or 0)) if ok else "failed"
            with st.expander("%s   ·   %s   ·   %s" % (a.get("label"), a.get("family"), meta), expanded=False):
                if ok:
                    st.markdown(a.get("answer") or "_(empty)_")
                else:
                    info = council.rate_limit_detail(a.get("error"))
                    if info:
                        msg = "**%s.** %s" % (info["summary"], info["detail"])
                        (st.error if info["scope"] == "day" else st.warning)(msg)
                    else:
                        st.error(a.get("error") or "failed")


def _esc(s) -> str:
    return (str(s if s is not None else "")
            .replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


def render_stage2(container, view: dict):
    reviews = view.get("stage2", [])
    with container:
        stage_head("2", "Anonymized peer review",
                   "%d reviewers" % len(reviews) if reviews else "ranking each other")
        if not reviews:
            st.markdown('<div class="skel"></div><div class="skel"></div>', unsafe_allow_html=True)
            return
        combined = view.get("combined", [])
        if combined:
            chips = "".join(
                '<span class="rank-chip"><span class="rk">%d</span><b>%s</b> · %.0f</span>'
                % (i, _esc(lbl), sc) for i, (lbl, sc) in enumerate(combined, 1))
            st.markdown('<div class="rank-row"><span class="rank-lead">Combined ranking · Borda</span>%s</div>'
                        % chips, unsafe_allow_html=True)
        body = "".join(
            "<tr><td>%s</td><td>%s</td><td>%s</td><td class='mono'>%.1fs</td></tr>" % (
                _esc(r.get("label")),
                _esc(" › ".join(r.get("ranking"))) if r.get("ranking") else "—",
                "<span class='pill-ok'>parsed</span>" if r.get("parse_ok")
                else "<span class='pill-fail'>parse fail</span>",
                r.get("latency") or 0,
            ) for r in reviews)
        st.markdown(
            "<table class='s2'><thead><tr><th>Reviewer</th><th>Ranking</th><th>Status</th>"
            "<th>Latency</th></tr></thead><tbody>%s</tbody></table>" % body,
            unsafe_allow_html=True,
        )
        with st.expander("Reviewer critiques (raw)", expanded=False):
            for r in reviews:
                st.markdown("**%s** %s" % (r.get("label"), "" if r.get("parse_ok") else "· _parse failed_"))
                st.caption((r.get("raw") or r.get("error") or "")[:1500])


def render_metrics(container, view: dict):
    s1, s2 = view.get("stage1", []), view.get("stage2", [])
    with container:
        stage_head("✓", "Run metrics")
        c1, c2, c3, c4 = st.columns(4)
        total_tok = sum((a.get("prompt_tokens") or 0) + (a.get("completion_tokens") or 0) for a in s1)
        pf = sum(1 for r in s2 if not r.get("parse_ok"))
        c1.metric("Council size", len(s1))
        c2.metric("Stage-1 failures", sum(1 for a in s1 if not a.get("ok")))
        c3.metric("Stage-2 parse fails", "%d / %d" % (pf, len(s2)) if s2 else "0 / 0")
        c4.metric("Stage-1 tokens", total_tok)


def render_turn_compact(view: dict):
    """A prior conversation turn, shown compactly: the question and the final answer only, with the
    full stage breakdown (search, Stage 1/2, metrics) tucked behind an expander. Keeps a multi-turn
    followup thread readable instead of repeating the whole council machinery for every past turn."""
    st.markdown('<div class="q-card q-followup"><div class="q-eyebrow">Question</div>%s</div>'
                % _esc(view["question"]), unsafe_allow_html=True)
    render_final(st.container(), view)  # reuses the chairman card / rate-limit handling
    with st.expander("Show council details · stages, ranking, metrics", expanded=False):
        render_search(st.container(), view)
        render_stage1(st.container(), view)
        render_stage2(st.container(), view)
        render_metrics(st.container(), view)


def render_view(view: dict):
    sub = "preset `%s` · chairman %s · search %s · %s" % (
        view.get("preset"), view.get("chairman_label"),
        "on" if view.get("search_enabled") else "off", view.get("created_at") or "")
    st.markdown('<div class="muted">%s</div>' % sub, unsafe_allow_html=True)
    st.markdown('<div class="q-card"><div class="q-eyebrow">Question</div>%s</div>'
                % _esc(view["question"]), unsafe_allow_html=True)
    render_final(st.container(), view)
    render_search(st.container(), view)
    render_stage1(st.container(), view)
    render_stage2(st.container(), view)
    render_metrics(st.container(), view)


# =============================================================================================
# Live streaming run with progressive reveal
# =============================================================================================
def stream_run(question: str, council_keys, chairman_key, use_search, preset, history=None):
    final_ph = st.empty()      # final answer / contact card pinned ABOVE the stages
    stages_ph = st.empty()
    k2l = {k: MODELS.get(k, {}).get("label", k) for k in ALL_KEYS}
    view = {
        "question": question, "preset": preset,
        "chairman_label": k2l.get(chairman_key, chairman_key),
        "search_enabled": use_search, "search_results": [], "final_answer": "",
        "chairman_ok": False, "chairman_error": None, "chairman_latency": 0.0,
        "stage1": [], "stage2": [], "combined": [], "created_at": "",
    }

    def repaint():
        with stages_ph.container():
            render_search(st.container(), view)
            render_stage1(st.container(), view)
            render_stage2(st.container(), view)
            render_metrics(st.container(), view)

    status = st.status("Convening the council…", expanded=True)
    result = None
    for ev in council.run_council_stream(question, council_keys, chairman_key, use_search, preset,
                                         history=history):
        t = ev["type"]
        if t == "search_start":
            status.update(label="Searching the web for shared context…")
        elif t == "search_done":
            view["search_results"] = ev["results"]
            status.write("Web search · %d results" % len(ev["results"])); repaint()
        elif t == "stage1_start":
            status.update(label="Stage 1 · %d models answering independently…" % len(ev["models"]))
        elif t == "stage1_answer":
            view["stage1"].append(vars(ev["answer"]))
            status.write("Stage 1 ✓ %s" % ev["answer"].label); repaint()
        elif t == "stage1_done":
            # If EVERY model was rate-limited, short-circuit with the contact card (skip 2 & 3).
            s1 = view["stage1"]
            if s1 and not any(a.get("ok") for a in s1) and \
                    all(council.is_rate_limit_error(a.get("error")) for a in s1):
                details = [council.rate_limit_detail(a.get("error")) for a in s1]
                # Prefer a daily-quota explanation (the actionable one) if any member hit it.
                pick = next((d for d in details if d and d["scope"] == "day"),
                            next((d for d in details if d), None))
                note = ("%s. %s" % (pick["summary"], pick["detail"])) if pick else ""
                status.update(label="Shared usage limit reached.", state="error", expanded=False)
                render_contact_card(final_ph.container(), "rate_limit", note=note)
                return None
        elif t == "stage2_start":
            status.update(label="Stage 2 · anonymized peer review…")
        elif t == "stage2_review":
            view["stage2"].append(vars(ev["review"]))
            status.write("Stage 2 ✓ %s (%s)" %
                         (ev["review"].label, "parsed" if ev["review"].parse_ok else "PARSE FAIL"))
            repaint()
        elif t == "stage2_done":
            view["combined"] = [(k2l.get(mk, mk), sc) for mk, sc in ev["combined"]]; repaint()
        elif t == "stage2_skipped":
            status.write("Stage 2 skipped: %s" % ev["reason"])
        elif t == "stage3_start":
            status.update(label="Stage 3 · chairman synthesizing the final answer…")
        elif t == "stage3_done":
            cr = ev["final"]
            view.update(final_answer=cr.text, chairman_ok=cr.ok,
                        chairman_error=cr.error, chairman_latency=cr.latency)
            render_final(final_ph.container(), view)
        elif t == "result":
            result = ev["result"]
    status.update(label="Council complete.", state="complete", expanded=False)
    repaint()
    return result


# =============================================================================================
# Sidebar
# =============================================================================================
inject_css()

with st.sidebar:
    st.markdown('<div class="sec-label" style="margin-top:0">Council setup</div>', unsafe_allow_html=True)
    _preset_opts = ["diverse", "homogeneous", "custom"]
    preset = st.radio(
        "Preset", options=_preset_opts, index=_preset_opts.index(DEFAULT_PRESET),
        format_func=lambda x: PRESET_LABEL[x], key="preset", horizontal=True,
        help="A preset is a ready-made roster of council members. The project is about lineage "
             "diversity, so the presets vary which model families sit on the council.",
    )
    st.caption(PRESET_INFO[preset])

    default_members = st.session_state.get("custom_members", PRESETS["diverse"]) \
        if preset == "custom" else PRESETS[preset]
    council_keys = st.multiselect("Members", options=ALL_KEYS, default=default_members,
                                  format_func=label, key="members_%s" % preset)
    if preset == "custom":
        st.session_state["custom_members"] = council_keys

    chairman_key = st.selectbox("Chairman (synthesizer)", options=ALL_KEYS,
                                index=ALL_KEYS.index(CHAIRMAN_KEY) if CHAIRMAN_KEY in ALL_KEYS else 0,
                                format_func=label,
                                help="One model writes the final answer from everyone's input.")

    st.markdown('<div class="sec-label">Grounding</div>', unsafe_allow_html=True)
    use_search = st.toggle("Web-search grounding", value=False,
                           help="Inject the same top-5 DuckDuckGo results into every member's "
                                "prompt. Best for current/factual questions; off by default.")

    st.markdown('<div class="sec-label">About</div>', unsafe_allow_html=True)
    service_ready = not council.missing_keys(list(council_keys) + ([chairman_key] if chairman_key else []))
    st.markdown('<div class="svc"><span class="dot %s"></span>Service %s</div>' %
                ("dot-on" if service_ready else "dot-off", "online" if service_ready else "offline"),
                unsafe_allow_html=True)


# =============================================================================================
# Main
# =============================================================================================
st.markdown(
    '<div class="app-header"><div class="brand">%s</div>'
    '<div><div class="app-title">LLM Council <span class="badge">diversity experiment</span></div></div></div>'
    % BRAND_SVG,
    unsafe_allow_html=True,
)

# Always-visible AI disclaimer — sits above both tabs so it shows the moment the app loads.
st.markdown('<div class="ai-note">%s<div>%s</div></div>' % (INFO_SVG, DISCLAIMER_TEXT),
            unsafe_allow_html=True)

tab_council, tab_history = st.tabs(["Council", "History"])

with tab_council:
    # The conversation thread for this session: a list of {"question", "view"} turns.
    convo = st.session_state.setdefault("conversation", [])

    # Set class on body to highlight chat input when there's conversation history
    if convo:
        st.markdown(
            '<script>document.body.classList.add("has-conversation")</script>',
            unsafe_allow_html=True
        )
        st.markdown(
            '<div class="convo-banner"><div class="convo-banner-left">'
            '<span class="convo-badge">Conversation</span>'
            '<div class="convo-text"><b>%d turn%s</b> — ask a followup below to continue this thread</div>'
            '</div></div>'
            % (len(convo), "" if len(convo) == 1 else "s"),
            unsafe_allow_html=True,
        )
        if st.button("Clear context", key="new_chat_btn", help="Start a new conversation", use_container_width=False):
            st.session_state["conversation"] = []
            st.rerun()
    else:
        st.markdown(
            '<script>document.body.classList.remove("has-conversation")</script>',
            unsafe_allow_html=True
        )

    typed = st.chat_input("Ask the council…")
    question = typed or st.session_state.pop("example_q", None)

    # Render the conversation so far (oldest first); the live run for a new question appends below.
    # Older turns render compactly (answer + details-on-demand); the latest keeps the full view.
    for i, turn in enumerate(convo):
        if i == len(convo) - 1:
            render_view(turn["view"])
        else:
            render_turn_compact(turn["view"])
        st.divider()

    if question:
        if not council_keys:
            st.error("Select at least one council member in the sidebar.")
        elif not service_ready:
            render_contact_card(st.container(), "unavailable")
        else:
            history = [{"question": t["question"], "answer": t["view"].get("final_answer", "")}
                       for t in convo]
            res = stream_run(question, list(council_keys), chairman_key, use_search, preset,
                             history=history)
            if res is not None and res.chairman_ok:
                try:
                    storage.save_run(res)
                    convo.append({"question": question, "view": view_from_result(res)})
                    st.session_state["conversation"] = convo
                    st.toast("Answer ready ✓")
                except Exception as e:
                    st.warning("Could not save run: %s" % e)
    elif not convo:
        with st.container(border=True):
            st.markdown('<div class="eyebrow">%s Get started</div>'
                        '<div class="muted" style="margin-bottom:14px">Pick a preset and chairman in the '
                        'sidebar, then ask a question. Follow-up questions continue the same '
                        'conversation, so the council remembers what was already said. The default '
                        '<b style="color:var(--ink)">Diverse</b> council spans three model families. '
                        'Try one of these:</div>' % SPARK_SVG,
                        unsafe_allow_html=True)
            cols = st.columns(len(EXAMPLES))
            for i, ex in enumerate(EXAMPLES):
                if cols[i].button(ex, key="ex_%d" % i, use_container_width=True):
                    st.session_state["example_q"] = ex
                    st.rerun()

with tab_history:
    # Session-private history: scoped to THIS browser session only, never the shared DB — so
    # users on a multi-user deployment never see each other's runs.
    convo = st.session_state.get("conversation", [])
    st.caption("Your **session history** — private to this browser session and not shared with "
               "other users. It clears on reload or **New chat**.")
    if not convo:
        st.caption("No questions yet this session — ask the council on the Council tab.")
    else:
        labels = ["#%d · %s" % (
            i + 1, (t["question"][:80] + "…") if len(t["question"]) > 80 else t["question"],
        ) for i, t in enumerate(convo)]
        pick = st.selectbox("This session's questions", list(range(len(convo))),
                            format_func=lambda i: labels[i], index=len(convo) - 1)
        render_view(convo[pick]["view"])

st.markdown(
    '<div class="footer"><div class="footer-disc">%s</div>'
    'Built by <a href="%s" target="_blank" rel="noopener">%s</a>'
    ' · LLM Council — a diversity experiment in open-weight model ensembles</div>'
    % (DISCLAIMER_TEXT, CONTACT_LINKEDIN, CONTACT_NAME),
    unsafe_allow_html=True,
)
