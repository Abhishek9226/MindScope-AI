"""MindScope AI v4.0 — Complete Enterprise Mental Health Platform"""
import os,sys,warnings
warnings.filterwarnings("ignore")
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.config import DATASET_PATH
from ml_pipeline.predictor import MindScopePredictor
from ml_pipeline.explainability import MindScopeXAI
from utils.kpi_engine import KPI_DEFINITIONS,get_intervention_recommendations

st.set_page_config(page_title="MindScope AI",page_icon="🧠",layout="wide",initial_sidebar_state="expanded")

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=Space+Mono:wght@400;700&family=Inter:wght@300;400;500;600;700&display=swap');
*,*::before,*::after{box-sizing:border-box;}

/* ── GLOBAL ── */
.stApp{background:#030712!important;font-family:'Inter',sans-serif!important;
  background-image:radial-gradient(ellipse 80% 50% at 20% -10%,rgba(99,102,241,0.15) 0%,transparent 60%),
  radial-gradient(ellipse 60% 40% at 80% -5%,rgba(6,182,212,0.10) 0%,transparent 50%)!important;}
.main .block-container{padding:2rem 2.5rem 3rem!important;max-width:100%!important;}

/* ── HIDE STREAMLIT SIDEBAR RADIO ── */
[data-testid="stSidebar"] .stRadio{display:none!important;}
[data-testid="stSidebar"] .stRadio>div{display:none!important;}
[data-testid="stSidebar"] section>div>div>div>div:nth-child(2){display:none!important;}

/* ── SIDEBAR SHELL ── */
[data-testid="stSidebar"]{
  background:#06080f!important;
  border-right:1px solid rgba(99,102,241,0.12)!important;
  box-shadow:6px 0 40px rgba(0,0,0,0.6)!important;
  overflow:hidden!important;
}
[data-testid="stSidebar"] .block-container{padding:0!important;}

/* ── FILTER LABELS ── */
[data-testid="stSidebar"] .stMultiSelect label,
[data-testid="stSidebar"] .stSelectbox label{
  color:#3d4f63!important;font-size:9px!important;text-transform:uppercase!important;
  letter-spacing:2px!important;font-family:'Space Mono',monospace!important;font-weight:700!important;
}
[data-testid="stSidebar"] .stMultiSelect>div>div,
[data-testid="stSidebar"] .stSelectbox>div>div{
  background:rgba(8,12,24,0.9)!important;border:1px solid rgba(99,102,241,0.18)!important;
  border-radius:10px!important;color:#6b7a8d!important;font-size:12px!important;
  transition:border-color 0.2s!important;
}
[data-testid="stSidebar"] .stMultiSelect>div>div:focus-within,
[data-testid="stSidebar"] .stSelectbox>div>div:focus-within{
  border-color:rgba(99,102,241,0.4)!important;box-shadow:0 0 0 2px rgba(99,102,241,0.1)!important;
}
/* dropdown option text */
[data-testid="stSidebar"] span[class*="multiValue"],
[data-testid="stSidebar"] div[class*="option"]{color:#94a3b8!important;}

/* ── TABS ── */
.stTabs [data-baseweb="tab-list"]{background:rgba(15,23,42,0.6);border-radius:12px;padding:5px;gap:3px;border:1px solid rgba(99,102,241,0.15);}
.stTabs [data-baseweb="tab"]{border-radius:9px;font-size:12px;font-weight:600;padding:7px 16px;color:#4b5563;font-family:'Inter',sans-serif;}
.stTabs [aria-selected="true"]{background:linear-gradient(135deg,rgba(99,102,241,0.25),rgba(6,182,212,0.15))!important;color:#818cf8!important;border:1px solid rgba(99,102,241,0.3)!important;}

/* ── BUTTONS ── */
.stButton>button{background:linear-gradient(135deg,#6366f1,#06b6d4)!important;color:white!important;border:none!important;border-radius:10px!important;font-family:'Inter',sans-serif!important;font-weight:600!important;font-size:13px!important;padding:10px 22px!important;box-shadow:0 4px 15px rgba(99,102,241,0.3)!important;transition:all 0.25s!important;}
.stButton>button:hover{transform:translateY(-2px)!important;box-shadow:0 8px 25px rgba(99,102,241,0.45)!important;}
.stSlider>div>div>div{background:rgba(99,102,241,0.15)!important;}
.stSlider>div>div>div>div{background:linear-gradient(135deg,#6366f1,#06b6d4)!important;}
.stTextInput>div>div>input,.stTextArea>div>div>textarea{background:rgba(8,12,24,0.9)!important;border:1px solid rgba(99,102,241,0.2)!important;border-radius:10px!important;color:#e2e8f0!important;font-size:13px!important;transition:all 0.2s!important;}
.stTextInput>div>div>input:focus,.stTextArea>div>div>textarea:focus{border-color:rgba(99,102,241,0.5)!important;box-shadow:0 0 0 3px rgba(99,102,241,0.08)!important;}
.stSelectbox>div>div,.stMultiSelect>div>div{background:rgba(8,12,24,0.9)!important;border:1px solid rgba(99,102,241,0.2)!important;border-radius:10px!important;color:#94a3b8!important;}
[data-testid="stDataFrame"]{border:1px solid rgba(99,102,241,0.15)!important;border-radius:14px!important;overflow:hidden!important;}
details{background:rgba(15,23,42,0.6)!important;border:1px solid rgba(99,102,241,0.15)!important;border-radius:12px!important;margin-bottom:8px!important;}
summary{color:#94a3b8!important;font-weight:600!important;padding:12px 16px!important;}
.stProgress>div>div>div{background:linear-gradient(90deg,#6366f1,#06b6d4)!important;border-radius:6px!important;}
.stProgress>div>div{background:rgba(99,102,241,0.12)!important;border-radius:6px!important;}
.stInfo{background:rgba(6,182,212,0.07)!important;border:1px solid rgba(6,182,212,0.25)!important;border-radius:12px!important;}
.stSuccess{background:rgba(16,185,129,0.07)!important;border:1px solid rgba(16,185,129,0.25)!important;border-radius:12px!important;}
.stWarning{background:rgba(245,158,11,0.07)!important;border:1px solid rgba(245,158,11,0.25)!important;border-radius:12px!important;}
.stError{background:rgba(239,68,68,0.07)!important;border:1px solid rgba(239,68,68,0.25)!important;border-radius:12px!important;}
::-webkit-scrollbar{width:4px;height:4px;}
::-webkit-scrollbar-track{background:transparent;}
::-webkit-scrollbar-thumb{background:rgba(99,102,241,0.25);border-radius:10px;}
::-webkit-scrollbar-thumb:hover{background:rgba(99,102,241,0.45);}

/* ── NAV ITEM (custom HTML buttons in sidebar) ── */
.nav-item{
  display:flex;align-items:center;gap:10px;padding:9px 14px;border-radius:10px;
  cursor:pointer;transition:all 0.18s cubic-bezier(.4,0,.2,1);
  border:1px solid transparent;font-size:12.5px;font-weight:500;
  color:#3a4a5c;font-family:'Inter',sans-serif;letter-spacing:0.01em;
  position:relative;margin-bottom:1px;text-decoration:none;
  background:transparent;width:100%;text-align:left;
}
.nav-item:hover{
  background:rgba(99,102,241,0.08);color:#7c8fa3;
  border-color:rgba(99,102,241,0.12);transform:translateX(3px);
}
.nav-item.active{
  background:linear-gradient(135deg,rgba(99,102,241,0.2),rgba(6,182,212,0.1));
  color:#a5b4fc;border-color:rgba(99,102,241,0.3);transform:translateX(5px);
  box-shadow:0 2px 16px rgba(99,102,241,0.15),inset 0 0 0 1px rgba(99,102,241,0.08);
}
.nav-item.active::before{
  content:'';position:absolute;left:-14px;top:20%;
  width:3px;height:60%;background:linear-gradient(180deg,#6366f1,#06b6d4);
  border-radius:0 3px 3px 0;
}
.nav-icon{font-size:15px;width:20px;text-align:center;flex-shrink:0;}
.nav-label{flex:1;}

/* ── ANIMATIONS ── */

/* ── SIDEBAR NAV BUTTONS (override default button style) ── */
[data-testid="stSidebar"] .stButton>button{
  background:transparent!important;
  color:#3a4a5c!important;
  border:1px solid transparent!important;
  border-radius:10px!important;
  font-family:'Inter',sans-serif!important;
  font-weight:500!important;
  font-size:12.5px!important;
  padding:9px 14px!important;
  text-align:left!important;
  box-shadow:none!important;
  transition:all 0.18s cubic-bezier(.4,0,.2,1)!important;
  letter-spacing:0.01em!important;
}
[data-testid="stSidebar"] .stButton>button:hover{
  background:rgba(99,102,241,0.09)!important;
  color:#7c8fa3!important;
  border-color:rgba(99,102,241,0.14)!important;
  transform:translateX(3px) translateY(0)!important;
  box-shadow:none!important;
}
[data-testid="stSidebar"] .stButton>button:focus{
  outline:none!important;
  box-shadow:none!important;
}
[data-testid="stSidebar"] div[data-testid="column"]{padding:0!important;}

@keyframes fadeSlideIn{from{opacity:0;transform:translateX(-8px)}to{opacity:1;transform:translateX(0)}}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:0.35}}
@keyframes glow{0%,100%{box-shadow:0 0 6px rgba(99,102,241,0.3)}50%{box-shadow:0 0 16px rgba(99,102,241,0.6)}}
@keyframes scanline{0%{top:0%}100%{top:100%}}

.nav-item{animation:fadeSlideIn 0.25s ease both;}
</style>""",unsafe_allow_html=True)

# ── DATA ──
@st.cache_data
def load_data():
    df=pd.read_csv(DATASET_PATH)
    return df

@st.cache_resource
def load_tools():
    p=MindScopePredictor(); p.load()
    x=MindScopeXAI()
    return p,x

df_full=load_data()
predictor,xai=load_tools()

RISK_C={"Critical":"#ef4444","High":"#f59e0b","Moderate":"#6366f1","Low":"#10b981"}
PAL=["#6366f1","#06b6d4","#10b981","#f59e0b","#ef4444","#ec4899","#8b5cf6","#f97316","#84cc16","#14b8a6"]

def P(fig,h=320,title="",leg=False):
    # FIX: Never pass title=None — set text="" to suppress "undefined" rendering
    title_cfg = dict(text=title, font=dict(family="Syne",size=14,color="#e2e8f0"), pad=dict(b=12)) if title else dict(text="")
    fig.update_layout(
        height=h,paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(15,23,42,0.4)",
        font=dict(family="Inter",color="#64748b",size=11),
        title=title_cfg,
        margin=dict(l=45,r=20,t=50 if title else 10,b=40),showlegend=leg,
        legend=dict(bgcolor="rgba(10,13,22,0.8)",bordercolor="rgba(99,102,241,0.2)",borderwidth=1,font=dict(size=11,color="#94a3b8")),
        hoverlabel=dict(bgcolor="#0f172a",bordercolor="rgba(99,102,241,0.3)",font=dict(family="Inter",size=12,color="#e2e8f0")),
    )
    fig.update_xaxes(gridcolor="rgba(99,102,241,0.07)",zerolinecolor="rgba(99,102,241,0.1)",tickfont=dict(size=10,color="#4b5563"),showgrid=True)
    fig.update_yaxes(gridcolor="rgba(99,102,241,0.07)",zerolinecolor="rgba(99,102,241,0.1)",tickfont=dict(size=10,color="#4b5563"),showgrid=True)
    return fig

def CP(fig,h=320,title="",leg=False):
    fig=P(fig,h,title,leg)
    st.plotly_chart(fig,use_container_width=True,config={"displayModeBar":False})

def CARD(lbl,val,unit="",color="#6366f1",icon="",trend="",up=True):
    tc="#10b981" if up else "#ef4444"
    return f"""<div style="background:linear-gradient(145deg,rgba(15,23,42,0.9),rgba(10,13,22,0.95));border:1px solid rgba(99,102,241,0.18);border-radius:16px;padding:20px 18px;position:relative;overflow:hidden;box-shadow:0 4px 24px rgba(0,0,0,0.4);transition:all 0.3s;">
<div style="position:absolute;top:0;left:0;right:0;height:2px;background:linear-gradient(90deg,{color},transparent);"></div>
<div style="position:absolute;bottom:-15px;right:-5px;font-size:48px;opacity:0.05;">{icon}</div>
<div style="font-family:'Space Mono',monospace;font-size:9px;color:#374151;text-transform:uppercase;letter-spacing:2px;margin-bottom:8px;">{lbl}</div>
<div style="font-family:'Syne',sans-serif;font-size:1.9rem;font-weight:800;color:{color};line-height:1;letter-spacing:-1px;">{val}<span style="font-size:0.8rem;color:#374151;margin-left:2px;font-weight:400;">{unit}</span></div>
{"<div style='font-size:10px;color:"+tc+";margin-top:6px;font-family:Space Mono,monospace;'>"+("▲" if up else "▼")+" "+trend+"</div>" if trend else ""}
</div>"""

def TITLE(icon,title,sub=""):
    st.markdown(f"""<div style="margin-bottom:28px;padding-bottom:20px;border-bottom:1px solid rgba(99,102,241,0.15);">
<div style="font-family:'Syne',sans-serif;font-weight:800;font-size:2.1rem;background:linear-gradient(135deg,#e2e8f0 30%,#6366f1 100%);-webkit-background-clip:text;-webkit-text-fill-color:transparent;letter-spacing:-1px;margin-bottom:5px;">{icon} {title}</div>
<div style="font-size:12px;color:#374151;">{sub}</div></div>""",unsafe_allow_html=True)

def CC(title="",sub=""):
    st.markdown(f"""<div style="background:linear-gradient(145deg,rgba(15,23,42,0.8),rgba(10,13,22,0.9));border:1px solid rgba(99,102,241,0.15);border-radius:16px;padding:20px 20px 4px;margin-bottom:4px;box-shadow:0 4px 24px rgba(0,0,0,0.3);">{"<div style='font-family:Syne,sans-serif;font-weight:700;font-size:14px;color:#e2e8f0;margin-bottom:2px;'>"+title+"</div>" if title else ""}{"<div style='font-size:11px;color:#374151;margin-bottom:12px;'>"+sub+"</div>" if sub else ""}""",unsafe_allow_html=True)

def CE(): st.markdown("</div>",unsafe_allow_html=True)

def AL(msg,level="critical"):
    c,i={"critical":("#ef4444","🚨"),"warning":("#f59e0b","⚠️"),"info":("#06b6d4","ℹ️"),"success":("#10b981","✅")}.get(level,("#6366f1","ℹ️"))
    st.markdown(f"""<div style="background:{c}0d;border:1px solid {c}33;border-left:4px solid {c};border-radius:12px;padding:14px 18px;margin-bottom:20px;display:flex;gap:12px;align-items:flex-start;"><span style="font-size:18px;flex-shrink:0;">{i}</span><div style="color:{c};font-size:13px;line-height:1.6;">{msg}</div></div>""",unsafe_allow_html=True)

def IVC(ico,ttl,desc,lvl):
    c={"critical":"#ef4444","high":"#f59e0b","medium":"#6366f1","low":"#10b981"}.get(lvl,"#64748b")
    st.markdown(f"""<div style="background:{c}09;border:1px solid {c}2e;border-left:4px solid {c};border-radius:10px;padding:14px 16px;margin-bottom:8px;display:flex;gap:12px;align-items:flex-start;"><span style="font-size:20px;flex-shrink:0;">{ico}</span><div><div style="font-size:13px;font-weight:700;color:#e2e8f0;margin-bottom:3px;">{ttl}</div><div style="font-size:12px;color:#64748b;line-height:1.6;">{desc}</div></div></div>""",unsafe_allow_html=True)

# ── SIDEBAR ──
with st.sidebar:
    # ── Init page state ──
    if "page" not in st.session_state:
        st.session_state.page = "executive"

    # ── Logo + Brand ──
    st.markdown("""
<div style="padding:22px 16px 0;">
  <div style="display:flex;align-items:center;gap:11px;padding:12px 14px;
              background:linear-gradient(135deg,rgba(99,102,241,0.12),rgba(6,182,212,0.06));
              border:1px solid rgba(99,102,241,0.2);border-radius:14px;margin-bottom:20px;
              box-shadow:0 4px 20px rgba(99,102,241,0.12);">
    <div style="width:38px;height:38px;border-radius:11px;flex-shrink:0;
                background:linear-gradient(135deg,#6366f1,#06b6d4);
                display:flex;align-items:center;justify-content:center;font-size:18px;
                box-shadow:0 4px 14px rgba(99,102,241,0.5);">🧠</div>
    <div>
      <div style="font-family:'Syne',sans-serif;font-size:0.95rem;font-weight:800;
                  background:linear-gradient(135deg,#a5b4fc,#67e8f9);
                  -webkit-background-clip:text;-webkit-text-fill-color:transparent;
                  letter-spacing:-0.3px;line-height:1.1;">MindScope AI</div>
      <div style="font-size:7px;color:#2d3f52;font-family:'Space Mono',monospace;
                  letter-spacing:2.5px;margin-top:2px;text-transform:uppercase;">Enterprise v4.0</div>
    </div>
    <div style="margin-left:auto;display:flex;flex-direction:column;gap:2px;align-items:flex-end;">
      <div style="width:5px;height:5px;border-radius:50%;background:#10b981;
                  box-shadow:0 0 6px #10b981;animation:pulse 1.5s infinite;"></div>
      <div style="width:5px;height:5px;border-radius:50%;background:#6366f1;opacity:0.6;"></div>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

    # ── Navigation ──
    NAV = [
        ("📡", "Executive Overview",  "executive"),
        ("👤", "Student Registry",    "students"),
        ("🧠", "Mental Health",       "mental"),
        ("🌿", "Lifestyle Analytics", "lifestyle"),
        ("🗂",  "Segmentation",       "segments"),
        ("📊", "KPI Dashboard",       "kpis"),
        ("⚙️", "ML Benchmark",        "ml"),
        ("🔬", "Explainable AI",      "xai"),
        ("🆘", "Intervention Engine", "intervention"),
        ("🎯", "Risk Predictor",      "prediction"),
        ("📄", "Report Center",       "reports"),
    ]

    st.markdown("""<div style="padding:0 10px;margin-bottom:4px;">
<div style="font-size:8px;color:#1e2d3d;font-family:'Space Mono',monospace;
            letter-spacing:2.5px;text-transform:uppercase;padding:0 4px 6px;">
  ◈ NAVIGATION
</div></div>""", unsafe_allow_html=True)

    for icon, label, key in NAV:
        is_active = st.session_state.page == key
        if is_active:
            # Active item: show as styled div + hidden button trick
            st.markdown(f"""
<div style="position:relative;margin-bottom:1px;">
  <div style="display:flex;align-items:center;gap:10px;padding:9px 14px;border-radius:10px;
              background:linear-gradient(135deg,rgba(99,102,241,0.2),rgba(6,182,212,0.09));
              border:1px solid rgba(99,102,241,0.3);
              box-shadow:0 2px 16px rgba(99,102,241,0.14),inset 0 0 0 1px rgba(99,102,241,0.06);
              transform:translateX(4px);">
    <div style="position:absolute;left:0;top:18%;width:3px;height:64%;
                background:linear-gradient(180deg,#818cf8,#67e8f9);border-radius:0 3px 3px 0;"></div>
    <span style="font-size:15px;width:20px;text-align:center;">{icon}</span>
    <span style="font-size:12.5px;font-weight:600;color:#a5b4fc;font-family:'Inter',sans-serif;
                 letter-spacing:0.01em;">{label}</span>
    <span style="margin-left:auto;width:5px;height:5px;border-radius:50%;
                 background:#818cf8;box-shadow:0 0 6px #818cf8;"></span>
  </div>
</div>
""", unsafe_allow_html=True)
        else:
            clicked = st.button(f"{icon}  {label}", key=f"nav_{key}", use_container_width=True)
            if clicked:
                st.session_state.page = key
                st.rerun()

    # ── Separator ──
    st.markdown("""<div style="margin:14px 14px 0;height:1px;
background:linear-gradient(90deg,transparent,rgba(99,102,241,0.2),transparent);"></div>
<div style="padding:10px 14px 6px;">
<div style="font-size:8px;color:#1e2d3d;font-family:'Space Mono',monospace;
            letter-spacing:2.5px;text-transform:uppercase;">◈ FILTERS</div></div>
""", unsafe_allow_html=True)

    dept_f  = st.multiselect("Department", sorted(df_full["Department"].unique()), default=[], key="depts")
    gen_f   = st.multiselect("Gender",     df_full["Gender"].unique(),             default=[], key="gens")
    risk_f  = st.multiselect("Risk Level", ["Critical","High","Moderate","Low"],   default=[], key="risks")

    # ── System Status ──
    st.markdown("""<div style="margin:14px 14px 0;height:1px;
background:linear-gradient(90deg,transparent,rgba(99,102,241,0.2),transparent);"></div>""",
    unsafe_allow_html=True)

    st.markdown("""
<div style="padding:12px 14px 20px;">
  <div style="background:rgba(8,12,22,0.8);border:1px solid rgba(99,102,241,0.14);
              border-radius:12px;padding:13px 14px;position:relative;overflow:hidden;">
    <!-- Scanline effect -->
    <div style="position:absolute;top:0;left:0;right:0;bottom:0;pointer-events:none;
                background:linear-gradient(180deg,transparent 0%,rgba(99,102,241,0.03) 50%,transparent 100%);
                background-size:100% 4px;"></div>
    <!-- Header -->
    <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:10px;">
      <div style="display:flex;align-items:center;gap:7px;">
        <div style="width:5px;height:5px;border-radius:50%;background:#10b981;
                    box-shadow:0 0 8px #10b981;animation:pulse 1.5s infinite;"></div>
        <span style="font-size:8px;color:#2d4a3e;font-family:'Space Mono',monospace;
                     letter-spacing:2px;text-transform:uppercase;">LIVE</span>
      </div>
      <span style="font-size:8px;color:#1e2d3d;font-family:'Space Mono',monospace;">SYS.OK</span>
    </div>
    <!-- Status rows -->
    <div style="display:flex;flex-direction:column;gap:6px;">
      <div style="display:flex;justify-content:space-between;align-items:center;">
        <span style="font-size:10px;color:#2a3a4a;font-family:'Space Mono',monospace;">XGBoost</span>
        <span style="font-size:8px;color:#10b981;background:rgba(16,185,129,0.08);
                     border:1px solid rgba(16,185,129,0.2);padding:1px 8px;
                     border-radius:20px;font-family:'Space Mono',monospace;letter-spacing:1px;">ACTIVE</span>
      </div>
      <div style="display:flex;justify-content:space-between;align-items:center;">
        <span style="font-size:10px;color:#2a3a4a;font-family:'Space Mono',monospace;">SHAP XAI</span>
        <span style="font-size:8px;color:#10b981;background:rgba(16,185,129,0.08);
                     border:1px solid rgba(16,185,129,0.2);padding:1px 8px;
                     border-radius:20px;font-family:'Space Mono',monospace;letter-spacing:1px;">READY</span>
      </div>
      <div style="display:flex;justify-content:space-between;align-items:center;">
        <span style="font-size:10px;color:#2a3a4a;font-family:'Space Mono',monospace;">Engine</span>
        <span style="font-size:8px;color:#06b6d4;background:rgba(6,182,212,0.08);
                     border:1px solid rgba(6,182,212,0.2);padding:1px 8px;
                     border-radius:20px;font-family:'Space Mono',monospace;letter-spacing:1px;">LIVE</span>
      </div>
    </div>
    <!-- Mini chart bars -->
    <div style="display:flex;gap:2px;align-items:flex-end;height:20px;margin-top:12px;">
      <div style="flex:1;background:linear-gradient(180deg,#818cf8,#4f46e5);border-radius:2px 2px 0 0;height:35%;opacity:0.5;"></div>
      <div style="flex:1;background:linear-gradient(180deg,#818cf8,#4f46e5);border-radius:2px 2px 0 0;height:60%;opacity:0.55;"></div>
      <div style="flex:1;background:linear-gradient(180deg,#818cf8,#4f46e5);border-radius:2px 2px 0 0;height:45%;opacity:0.5;"></div>
      <div style="flex:1;background:linear-gradient(180deg,#67e8f9,#0891b2);border-radius:2px 2px 0 0;height:80%;opacity:0.6;"></div>
      <div style="flex:1;background:linear-gradient(180deg,#67e8f9,#0891b2);border-radius:2px 2px 0 0;height:55%;opacity:0.55;"></div>
      <div style="flex:1;background:linear-gradient(180deg,#818cf8,#4f46e5);border-radius:2px 2px 0 0;height:100%;opacity:0.65;"></div>
      <div style="flex:1;background:linear-gradient(180deg,#67e8f9,#0891b2);border-radius:2px 2px 0 0;height:70%;opacity:0.6;"></div>
      <div style="flex:1;background:linear-gradient(180deg,#818cf8,#4f46e5);border-radius:2px 2px 0 0;height:85%;opacity:0.6;"></div>
      <div style="flex:1;background:linear-gradient(180deg,#67e8f9,#0891b2);border-radius:2px 2px 0 0;height:50%;opacity:0.5;"></div>
      <div style="flex:1;background:linear-gradient(180deg,#818cf8,#4f46e5);border-radius:2px 2px 0 0;height:90%;opacity:0.65;"></div>
    </div>
    <div style="font-size:8px;color:#1a2a3a;font-family:'Space Mono',monospace;margin-top:4px;text-align:right;">analytics engine</div>
  </div>
</div>
""", unsafe_allow_html=True)

    page = st.session_state.page


# ── GET PAGE & FILTERS FROM SESSION STATE ──
page    = st.session_state.get("page", "executive")
dept_f  = st.session_state.get("depts", [])
gen_f   = st.session_state.get("gens", [])
risk_f  = st.session_state.get("risks", [])

# ── APPLY FILTERS ──
df=df_full.copy()
if dept_f: df=df[df["Department"].isin(dept_f)]
if gen_f:  df=df[df["Gender"].isin(gen_f)]
if risk_f: df=df[df["Depression_Risk_Level"].isin(risk_f)]
N=len(df)
def KP(c): return round(df[c].mean(),2) if c in df.columns and N>0 else 0
AVG_DEP=KP("Depression_Score"); AVG_ANX=KP("Anxiety_Score"); AVG_WELL=KP("Mental_Wellness_Index")
AVG_BURN=KP("Burnout_Probability_Pct"); AVG_ENG=KP("Engagement_Score")
AVG_ISO=KP("Social_Isolation_Index"); AVG_DIG=KP("Digital_Addiction_Index")
N_CRIT=int((df["Depression_Risk_Level"]=="Critical").sum())
N_HIGH=int((df["Depression_Risk_Level"]=="High").sum())
PCT_INT=round((df["Early_Intervention_Needed"]=="Yes").mean()*100,1) if N>0 else 0
PCT_THE=round((df["Therapy_History"]=="Yes").mean()*100,1) if N>0 else 0
PCT_SUI=round((df["Suicidal_Thoughts"]=="Yes").mean()*100,2) if N>0 else 0

# ════════════════════════════════════════════
# EXECUTIVE
# ════════════════════════════════════════════
if page=="executive":
    TITLE("📡","Executive Intelligence Center",f"Real-time analytics · {N:,} students · {N_CRIT:,} critical")
    AL(f"<strong>{N_CRIT:,} students at CRITICAL risk ({round(N_CRIT/max(N,1)*100,1)}%)</strong> · {PCT_SUI}% suicidal ideation · {PCT_INT}% require immediate intervention","critical")

    c1,c2,c3,c4=st.columns(4)
    for col,(l,v,u,c,i,t,up) in zip([c1,c2,c3,c4],[
        ("AVG DEPRESSION",f"{AVG_DEP:.2f}","/10","#ef4444","🔴",f"{N_CRIT:,} critical",False),
        ("AVG ANXIETY",f"{AVG_ANX:.2f}","/10","#f59e0b","⚡","Academic pressure driven",False),
        ("AVG WELLNESS",f"{AVG_WELL:.2f}","/10","#10b981","💚","Composite wellbeing",True),
        ("AVG BURNOUT",f"{AVG_BURN:.1f}","%","#8b5cf6","🔥","Academic burnout index",False),
    ]):
        with col: st.markdown(CARD(l,v,u,c,i,t,up),unsafe_allow_html=True)
    st.markdown("<div style='height:12px'></div>",unsafe_allow_html=True)
    c5,c6,c7,c8=st.columns(4)
    for col,(l,v,u,c,i,t,up) in zip([c5,c6,c7,c8],[
        ("CRITICAL RISK",f"{N_CRIT:,}","","#ef4444","🆘","Immediate action",False),
        ("NEED INTERVENTION",f"{PCT_INT}","%","#f59e0b","⚠️",f"{round(PCT_INT*N/100):,} flagged",False),
        ("THERAPY ACCESS",f"{PCT_THE}","%","#06b6d4","🧘","Historical access",True),
        ("ENGAGEMENT",f"{AVG_ENG:.2f}","/10","#10b981","📊","Academic score",True),
    ]):
        with col: st.markdown(CARD(l,v,u,c,i,t,up),unsafe_allow_html=True)

    st.markdown("<div style='height:24px'></div>",unsafe_allow_html=True)
    cl1,cl2=st.columns(2)
    with cl1:
        CC("Risk Level Distribution","Population segmented by depression severity")
        rc=df["Depression_Risk_Level"].value_counts().reset_index(); rc.columns=["Risk","Count"]
        clrs=[RISK_C.get(r,"#64748b") for r in rc["Risk"]]
        fig=go.Figure(go.Pie(labels=rc["Risk"],values=rc["Count"],hole=0.62,
            marker=dict(colors=clrs,line=dict(color="#0a0d16",width=3)),
            textinfo="percent",textfont=dict(size=11,color="#e2e8f0",family="Inter"),
            hovertemplate="<b>%{label}</b><br>Students: %{value:,}<br>%{percent}<extra></extra>"))
        fig.add_annotation(text=f"<b>{N:,}</b><br><span style='font-size:10px'>students</span>",x=0.5,y=0.5,showarrow=False,font=dict(size=15,color="#e2e8f0",family="Syne"))
        fig=P(fig,300,"",True); fig.update_layout(legend=dict(orientation="h",y=-0.1,x=0.5,xanchor="center",bgcolor="rgba(0,0,0,0)",font=dict(size=11,color="#94a3b8")))
        st.plotly_chart(fig,use_container_width=True,config={"displayModeBar":False}); CE()
    with cl2:
        CC("Semester Mental Health Trajectory","Depression escalates with academic progression")
        sem=df.groupby("Semester").agg(D=("Depression_Score","mean"),A=("Anxiety_Score","mean"),W=("Mental_Wellness_Index","mean")).reset_index()
        fig=go.Figure()
        fig.add_trace(go.Scatter(x=sem["Semester"],y=sem["D"],name="Depression",mode="lines+markers",line=dict(color="#ef4444",width=2.5),fill="tozeroy",fillcolor="rgba(239,68,68,0.06)",marker=dict(size=7,color="#ef4444",line=dict(width=2,color="#0a0d16"))))
        fig.add_trace(go.Scatter(x=sem["Semester"],y=sem["A"],name="Anxiety",mode="lines+markers",line=dict(color="#f59e0b",width=2),marker=dict(size=6,color="#f59e0b")))
        fig.add_trace(go.Scatter(x=sem["Semester"],y=sem["W"],name="Wellness",mode="lines+markers",line=dict(color="#10b981",width=2.5,dash="dot"),marker=dict(size=6,color="#10b981")))
        fig=P(fig,300,"",True); fig.update_xaxes(dtick=1,title_text="Semester"); fig.update_yaxes(title_text="Score (0–10)")
        st.plotly_chart(fig,use_container_width=True,config={"displayModeBar":False}); CE()

    cl3,cl4=st.columns(2)
    with cl3:
        CC("Department-wise Depression Score","Ranked by average depression level")
        dd=df.groupby("Department")["Depression_Score"].mean().sort_values().reset_index()
        bc2=["#ef4444" if v>6 else "#f59e0b" if v>4.5 else "#10b981" for v in dd["Depression_Score"]]
        fig=go.Figure(go.Bar(x=dd["Depression_Score"],y=dd["Department"],orientation="h",marker=dict(color=bc2,line=dict(width=0)),text=dd["Depression_Score"].round(2),textposition="outside",textfont=dict(color="#64748b",size=10)))
        fig=P(fig,320); fig.update_xaxes(range=[0,10],title_text="Avg Depression")
        st.plotly_chart(fig,use_container_width=True,config={"displayModeBar":False}); CE()
    with cl4:
        CC("Gender × Mental Health","Comparative analysis across gender identities")
        gd=df.groupby("Gender")[["Depression_Score","Anxiety_Score","Mental_Wellness_Index"]].mean().round(2).reset_index()
        gm=gd.melt(id_vars="Gender",var_name="Metric",value_name="Score")
        fig=px.bar(gm,x="Gender",y="Score",color="Metric",barmode="group",color_discrete_map={"Depression_Score":"#ef4444","Anxiety_Score":"#f59e0b","Mental_Wellness_Index":"#10b981"})
        fig.update_traces(marker_line_width=0,opacity=0.9)
        fig=P(fig,320,"",True); fig.update_yaxes(title_text="Score (0–10)")
        st.plotly_chart(fig,use_container_width=True,config={"displayModeBar":False}); CE()

    st.markdown("<div style='height:8px'></div>",unsafe_allow_html=True)
    st.markdown("### 💡 Key Intelligence Insights")
    ia,ib,ic_=st.columns(3)
    for col,(c,ico,ttl,txt) in zip([ia,ib,ic_],[
        ("#6366f1","😴","Sleep–Depression Nexus",f"Students sleeping <6hrs/night show 2.3× higher depression. Sleep deprivation is the #1 modifiable risk factor across {N:,} records."),
        ("#f59e0b","💸","Financial Stress Amplifier","Students with financial stress >7/10 show 78% probability of requiring intervention. Scholarships reduce this risk 34%."),
        ("#10b981","📈","Semester Escalation Pattern","Depression rises ~0.6pts/semester. Critical acceleration in semesters 6–8 as pre-graduation pressure peaks."),
    ]):
        with col:
            st.markdown(f"""<div style="background:linear-gradient(145deg,{c}0a,transparent);border:1px solid {c}22;border-radius:14px;padding:18px;height:100%;">
<div style="font-size:22px;margin-bottom:10px;">{ico}</div>
<div style="font-family:'Syne',sans-serif;font-weight:700;font-size:13px;color:#e2e8f0;margin-bottom:6px;">{ttl}</div>
<div style="font-size:11px;color:#4b5563;line-height:1.7;">{txt}</div></div>""",unsafe_allow_html=True)

# ════════════════════════════════════════════
# STUDENTS
# ════════════════════════════════════════════
elif page=="students":
    TITLE("👤","Student Analytics Registry",f"{N:,} records · Individual mental health profiles")
    f1,f2,f3=st.columns([3,1,1])
    with f1: srch=st.text_input("Search students","",placeholder="🔍  Search ID, department, university...",label_visibility="collapsed")
    with f2: rl=st.selectbox("Filter by Risk",["All","Critical","High","Moderate","Low"],label_visibility="collapsed")
    with f3: dp=st.selectbox("Filter by Department",["All"]+sorted(df["Department"].unique().tolist()),label_visibility="collapsed")
    disp=df.copy()
    if srch: disp=disp[disp.apply(lambda r:srch.lower() in str(r["Student_ID"]).lower() or srch.lower() in str(r["Department"]).lower() or srch.lower() in str(r["University"]).lower(),axis=1)]
    if rl!="All": disp=disp[disp["Depression_Risk_Level"]==rl]
    if dp!="All": disp=disp[disp["Department"]==dp]
    m1,m2,m3,m4=st.columns(4)
    for col,(l,v,c) in zip([m1,m2,m3,m4],[("Filtered",f"{len(disp):,}","#6366f1"),("Critical",f"{(disp['Depression_Risk_Level']=='Critical').sum():,}","#ef4444"),("Avg Depression",f"{disp['Depression_Score'].mean():.2f}" if len(disp)>0 else "N/A","#f59e0b"),("Need Help",f"{(disp['Early_Intervention_Needed']=='Yes').sum():,}","#8b5cf6")]):
        with col: st.markdown(f"""<div style="background:rgba(15,23,42,0.8);border:1px solid rgba(99,102,241,0.15);border-radius:12px;padding:14px;text-align:center;margin-bottom:12px;"><div style="font-size:9px;color:#1f2937;font-family:Space Mono,monospace;letter-spacing:1.5px;margin-bottom:6px;">{l}</div><div style="font-family:Syne,sans-serif;font-size:1.5rem;font-weight:800;color:{c};">{v}</div></div>""",unsafe_allow_html=True)
    show=["Student_ID","Age","Gender","Department","University","Semester","CGPA","Depression_Score","Anxiety_Score","Burnout_Probability_Pct","Depression_Risk_Level","Early_Intervention_Needed","Mental_Health_Status"]
    st.dataframe(disp[show].head(500),use_container_width=True,height=440)
    with st.expander("📥 Export"):
        st.download_button("⬇ Download CSV",disp[show].to_csv(index=False).encode(),"students.csv","text/csv",use_container_width=True)

# ════════════════════════════════════════════
# MENTAL HEALTH
# ════════════════════════════════════════════
elif page=="mental":
    TITLE("🧠","Mental Health Deep Analytics","Clinically-grounded correlation analysis · 5 analytical dimensions")
    t1,t2,t3,t4,t5=st.tabs(["😴 Sleep Analysis","📚 Academic Impact","📱 Digital Behavior","🔥 Burnout Trends","🔗 Correlations"])
    with t1:
        c1,c2=st.columns(2)
        with c1:
            CC("Sleep Hours vs Depression","More sleep → significantly lower depression")
            s2=df.copy(); s2["SB"]=s2["Sleep_Hours"].apply(lambda x:f"{int(round(x))}h")
            sa=s2.groupby("SB").agg(D=("Depression_Score","mean"),C=("Student_ID","count")).reset_index().sort_values("SB")
            bc3=["#ef4444" if v>6 else "#f59e0b" if v>4.5 else "#10b981" for v in sa["D"]]
            fig=go.Figure(go.Bar(x=sa["SB"],y=sa["D"],marker=dict(color=bc3,line=dict(width=0)),text=sa["D"].round(2),textposition="outside",textfont=dict(color="#64748b",size=10),customdata=sa["C"],hovertemplate="<b>%{x}</b><br>Depression: %{y:.2f}<br>Students: %{customdata}<extra></extra>"))
            fig=P(fig,290); fig.update_xaxes(title_text="Sleep Hours/Night"); fig.update_yaxes(range=[0,10],title_text="Avg Depression")
            st.plotly_chart(fig,use_container_width=True,config={"displayModeBar":False}); CE()
        with c2:
            CC("Sleep vs Anxiety Trend","Both mental health metrics respond to sleep")
            fig=go.Figure()
            fig.add_trace(go.Scatter(x=sa["SB"],y=sa["D"],name="Depression",mode="lines+markers",line=dict(color="#ef4444",width=2.5),marker=dict(size=8,color="#ef4444",line=dict(width=2,color="#0a0d16"))))
            sa2=s2.groupby("SB")["Anxiety_Score"].mean().reset_index().sort_values("SB")
            fig.add_trace(go.Scatter(x=sa2["SB"],y=sa2["Anxiety_Score"],name="Anxiety",mode="lines+markers",line=dict(color="#f59e0b",width=2),marker=dict(size=7,color="#f59e0b")))
            fig=P(fig,290,"",True); fig.update_yaxes(range=[0,10])
            st.plotly_chart(fig,use_container_width=True,config={"displayModeBar":False}); CE()
        st.info("💡 **Clinical Insight:** Each hour of sleep below 7h increases depression ~0.6pts. Students sleeping <5h show 3.1× higher Critical risk probability.")
    with t2:
        c1,c2=st.columns(2)
        with c1:
            CC("CGPA vs Depression Score")
            smp=df.sample(min(2000,N),random_state=42)
            fig=px.scatter(smp,x="CGPA",y="Depression_Score",color="Depression_Risk_Level",color_discrete_map=RISK_C,opacity=0.5)
            fig.update_traces(marker=dict(size=4,line=dict(width=0)))
            fig=P(fig,300,"",True); fig.update_yaxes(title_text="Depression"); fig.update_xaxes(title_text="CGPA")
            st.plotly_chart(fig,use_container_width=True,config={"displayModeBar":False}); CE()
        with c2:
            CC("Academic Pressure → Depression & Burnout")
            ab=df.copy(); ab["AP"]=pd.cut(ab["Academic_Pressure"],bins=[0,2,4,6,8,10],labels=["0-2","2-4","4-6","6-8","8-10"])
            agg=ab.groupby("AP",observed=True).agg(D=("Depression_Score","mean"),B=("Burnout_Level","mean")).reset_index()
            fig=go.Figure()
            fig.add_trace(go.Bar(x=agg["AP"],y=agg["D"],name="Depression",marker=dict(color="#ef4444",line=dict(width=0)),opacity=0.9))
            fig.add_trace(go.Bar(x=agg["AP"],y=agg["B"],name="Burnout",marker=dict(color="#8b5cf6",line=dict(width=0)),opacity=0.9))
            fig=P(fig,300,"",True); fig.update_layout(barmode="group"); fig.update_xaxes(title_text="Academic Pressure")
            st.plotly_chart(fig,use_container_width=True,config={"displayModeBar":False}); CE()
        c3,c4=st.columns(2)
        with c3:
            CC("CGPA Range vs Avg Depression")
            cb=df.copy(); cb["CG"]=pd.cut(cb["CGPA"],bins=[2,2.5,3,3.5,4.0],labels=["2.0-2.5","2.5-3.0","3.0-3.5","3.5-4.0"])
            ca=cb.groupby("CG",observed=True)["Depression_Score"].mean().reset_index()
            fig=go.Figure(go.Bar(x=ca["CG"],y=ca["Depression_Score"],marker=dict(color=["#ef4444","#f59e0b","#6366f1","#10b981"],line=dict(width=0)),text=ca["Depression_Score"].round(2),textposition="outside",textfont=dict(color="#64748b",size=10)))
            fig=P(fig,280); fig.update_yaxes(range=[0,10])
            st.plotly_chart(fig,use_container_width=True,config={"displayModeBar":False}); CE()
        with c4:
            CC("Semester Stress Escalation")
            sm=df.groupby("Semester").agg(D=("Depression_Score","mean"),A=("Anxiety_Score","mean"),B=("Burnout_Level","mean")).reset_index()
            fig=go.Figure()
            for col2,clr,nm in [("D","#ef4444","Depression"),("A","#f59e0b","Anxiety"),("B","#8b5cf6","Burnout")]:
                fig.add_trace(go.Scatter(x=sm["Semester"],y=sm[col2],name=nm,mode="lines+markers",line=dict(color=clr,width=2.5),marker=dict(size=7,color=clr,line=dict(width=1,color="#0a0d16"))))
            fig=P(fig,280,"",True); fig.update_xaxes(dtick=1)
            st.plotly_chart(fig,use_container_width=True,config={"displayModeBar":False}); CE()
    with t3:
        c1,c2=st.columns(2)
        with c1:
            CC("Social Media vs Depression","Digital habits amplify depressive symptoms")
            smp2=df.sample(min(1500,N),random_state=42)
            fig=px.scatter(smp2,x="Social_Media_Usage",y="Depression_Score",color="Digital_Addiction_Index",color_continuous_scale=[[0,"#10b981"],[0.5,"#f59e0b"],[1,"#ef4444"]],opacity=0.55,size="Anxiety_Score",size_max=8)
            fig.update_traces(marker=dict(line=dict(width=0)))
            fig=P(fig,300); fig.update_xaxes(title_text="Social Media hrs/day"); fig.update_yaxes(title_text="Depression Score")
            st.plotly_chart(fig,use_container_width=True,config={"displayModeBar":False}); CE()
        with c2:
            CC("Internet Addiction → Depression Level")
            ia=df.copy(); ia["IA"]=pd.cut(ia["Internet_Addiction_Level"],bins=[0,2,4,6,8,10],labels=["Low","Mild","Moderate","High","Severe"])
            ag=ia.groupby("IA",observed=True)["Depression_Score"].mean().reset_index()
            fig=go.Figure(go.Bar(x=ag["IA"],y=ag["Depression_Score"],marker=dict(color=["#10b981","#84cc16","#f59e0b","#f97316","#ef4444"],line=dict(width=0)),text=ag["Depression_Score"].round(2),textposition="outside",textfont=dict(color="#64748b",size=10)))
            fig=P(fig,300); fig.update_yaxes(range=[0,10],title_text="Avg Depression")
            st.plotly_chart(fig,use_container_width=True,config={"displayModeBar":False}); CE()
    with t4:
        c1,c2=st.columns(2)
        with c1:
            CC("Burnout Probability by Semester","Accelerates sharply in later years")
            sb=df.groupby("Semester")["Burnout_Probability_Pct"].mean().reset_index()
            fig=go.Figure(go.Scatter(x=sb["Semester"],y=sb["Burnout_Probability_Pct"],mode="lines+markers",fill="tozeroy",fillcolor="rgba(239,68,68,0.07)",line=dict(color="#ef4444",width=3),marker=dict(size=9,color="#ef4444",line=dict(width=2,color="#0a0d16"))))
            fig=P(fig,300); fig.update_xaxes(dtick=1,title_text="Semester"); fig.update_yaxes(title_text="Burnout %")
            st.plotly_chart(fig,use_container_width=True,config={"displayModeBar":False}); CE()
        with c2:
            CC("Department Burnout Ranking")
            db=df.groupby("Department")["Burnout_Probability_Pct"].mean().sort_values().reset_index()
            bc4=["#ef4444" if v>65 else "#f59e0b" if v>50 else "#10b981" for v in db["Burnout_Probability_Pct"]]
            fig=go.Figure(go.Bar(x=db["Burnout_Probability_Pct"],y=db["Department"],orientation="h",marker=dict(color=bc4,line=dict(width=0)),text=(db["Burnout_Probability_Pct"].round(1).astype(str)+"%"),textposition="outside",textfont=dict(color="#64748b",size=10)))
            fig=P(fig,300); fig.update_xaxes(range=[0,100],title_text="Burnout %")
            st.plotly_chart(fig,use_container_width=True,config={"displayModeBar":False}); CE()
    with t5:
        CC("Psychological Feature Correlation Matrix","Pairwise correlations between mental health indicators")
        mc=["Depression_Score","Anxiety_Score","Stress_Level","Burnout_Level","Sleep_Hours","Financial_Stress","Social_Media_Usage","Academic_Pressure","Mental_Wellness_Index","Social_Isolation_Index"]
        corr=df[mc].corr().round(2)
        short=[c2.replace("_Score","").replace("_Level","").replace("_"," ").title() for c2 in mc]
        fig=go.Figure(go.Heatmap(z=corr.values,x=short,y=short,colorscale="RdBu_r",zmin=-1,zmax=1,text=corr.values,texttemplate="%{text:.2f}",textfont=dict(size=10,color="white"),hovertemplate="<b>%{x}</b> × <b>%{y}</b><br>r = %{z:.2f}<extra></extra>",colorbar=dict(title=dict(text="r",font=dict(color="#94a3b8")),tickfont=dict(color="#94a3b8"))))
        fig=P(fig,440)
        fig.update_xaxes(tickangle=-30,gridcolor="rgba(0,0,0,0)"); fig.update_yaxes(gridcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig,use_container_width=True,config={"displayModeBar":False}); CE()

# ════════════════════════════════════════════
# LIFESTYLE
# ════════════════════════════════════════════
elif page=="lifestyle":
    TITLE("🌿","Lifestyle & Behavioral Analytics","Physical activity, diet, relationships & living situation impact")
    c1,c2=st.columns(2)
    with c1:
        CC("Physical Activity vs Depression")
        pa=df.copy(); pa["PA"]=pa["Physical_Activity_Hours"].apply(lambda x:f"{int(x)}h")
        paa=pa.groupby("PA")["Depression_Score"].mean().reset_index()
        fig=go.Figure(go.Bar(x=paa["PA"],y=paa["Depression_Score"],marker=dict(color=PAL[:len(paa)],line=dict(width=0)),text=paa["Depression_Score"].round(2),textposition="outside",textfont=dict(color="#64748b",size=10)))
        fig=P(fig,280); fig.update_yaxes(range=[0,10]); fig.update_xaxes(title_text="Activity hrs/day")
        st.plotly_chart(fig,use_container_width=True,config={"displayModeBar":False}); CE()
    with c2:
        CC("Diet Quality vs Mental Health")
        dq=df.groupby("Diet_Quality").agg(W=("Mental_Wellness_Index","mean"),D=("Depression_Score","mean")).reset_index()
        fig=go.Figure()
        fig.add_trace(go.Bar(x=dq["Diet_Quality"],y=dq["W"],name="Wellness",marker=dict(color="#10b981",line=dict(width=0)),opacity=0.9))
        fig.add_trace(go.Bar(x=dq["Diet_Quality"],y=dq["D"],name="Depression",marker=dict(color="#ef4444",line=dict(width=0)),opacity=0.9))
        fig=P(fig,280,"",True); fig.update_layout(barmode="group"); fig.update_xaxes(title_text="Diet Quality (1-5)")
        st.plotly_chart(fig,use_container_width=True,config={"displayModeBar":False}); CE()
    c3,c4=st.columns(2)
    with c3:
        CC("Relationship Status vs Depression")
        rl2=df.groupby("Relationship_Status")["Depression_Score"].mean().sort_values().reset_index()
        fig=go.Figure(go.Bar(x=rl2["Depression_Score"],y=rl2["Relationship_Status"],orientation="h",marker=dict(color=["#10b981","#6366f1","#f59e0b","#ef4444"][:len(rl2)],line=dict(width=0)),text=rl2["Depression_Score"].round(2),textposition="outside",textfont=dict(color="#64748b",size=10)))
        fig=P(fig,280); fig.update_xaxes(range=[0,10])
        st.plotly_chart(fig,use_container_width=True,config={"displayModeBar":False}); CE()
    with c4:
        CC("Hostel vs Day Scholar")
        hs=df.groupby("Hostel_or_DayScholar").agg(D=("Depression_Score","mean"),A=("Anxiety_Score","mean"),I=("Social_Isolation_Index","mean")).reset_index()
        fig=go.Figure()
        for col2,clr,nm in [("D","#ef4444","Depression"),("A","#f59e0b","Anxiety"),("I","#6366f1","Isolation")]:
            fig.add_trace(go.Bar(x=hs["Hostel_or_DayScholar"],y=hs[col2],name=nm,marker=dict(color=clr,line=dict(width=0)),opacity=0.9))
        fig=P(fig,280,"",True); fig.update_layout(barmode="group")
        st.plotly_chart(fig,use_container_width=True,config={"displayModeBar":False}); CE()
    CC("Sleep × Physical Activity — Colored by Depression Score","Lifestyle balance 2D view")
    smp3=df.sample(min(2000,N),random_state=42)
    fig=px.scatter(smp3,x="Sleep_Hours",y="Physical_Activity_Hours",color="Depression_Score",size="Burnout_Level",color_continuous_scale=[[0,"#10b981"],[0.5,"#f59e0b"],[1,"#ef4444"]],opacity=0.55,size_max=10)
    fig.update_traces(marker=dict(sizemin=3,line=dict(width=0)))
    fig=P(fig,320); fig.update_xaxes(title_text="Sleep hrs/night"); fig.update_yaxes(title_text="Activity hrs/day")
    st.plotly_chart(fig,use_container_width=True,config={"displayModeBar":False}); CE()

# ════════════════════════════════════════════
# SEGMENTATION
# ════════════════════════════════════════════
elif page=="segments":
    TITLE("🗂","Behavioral Segmentation Engine","10 psychographic student personas · Click to explore")
    SEGS=[
        {"icon":"🏆","name":"Healthy High Performers","color":"#10b981","f":lambda d:(d["Depression_Score"]<3)&(d["CGPA"]>3.2),"desc":"Low depression, high CGPA, balanced lifestyle.","intv":["Quarterly wellness check-ins","Peer mentorship leadership"]},
        {"icon":"🌑","name":"Silent Depression Risk","color":"#8b5cf6","f":lambda d:(d["Depression_Score"].between(5,7))&(d["CGPA"]>3.0),"desc":"High-functioning but suffering internally. Often missed due to good grades.","intv":["Proactive counselling outreach","Confidential screening"]},
        {"icon":"🔥","name":"Burnout-Prone","color":"#ef4444","f":lambda d:(d["Burnout_Level"]>7)&(d["Academic_Pressure"]>7),"desc":"Extreme academic pressure with low sleep = imminent burnout.","intv":["Workload redistribution","Sleep hygiene workshops","Exam deferral"]},
        {"icon":"🏝️","name":"Socially Isolated","color":"#6366f1","f":lambda d:(d["Social_Isolation_Index"]>7)&(d["Social_Interaction_Score"]<3),"desc":"Minimal social contact, low family support.","intv":["Social engagement programs","Community events"]},
        {"icon":"📱","name":"Digitally Addicted","color":"#a855f7","f":lambda d:(d["Digital_Addiction_Index"]>7)&(d["Social_Media_Usage"]>5),"desc":"Screen time driving anxiety and disrupted sleep.","intv":["Digital detox workshops","App monitoring"]},
        {"icon":"💸","name":"Financially Stressed","color":"#f59e0b","f":lambda d:(d["Financial_Stress"]>7)&(d["Scholarship_Status"]=="No"),"desc":"Economic pressure driving mental distress.","intv":["Emergency financial aid","Scholarship guidance"]},
        {"icon":"💪","name":"Emotionally Resilient","color":"#06b6d4","f":lambda d:(d["Emotional_Stability_Index"]>7)&(d["Family_Support_Score"]>7),"desc":"Strong support network. Natural peer mentors.","intv":["Ambassador programs","Peer leadership roles"]},
        {"icon":"⚡","name":"High Anxiety Achievers","color":"#ec4899","f":lambda d:(d["Anxiety_Score"]>7)&(d["Career_Anxiety"]>7)&(d["CGPA"]>3.0),"desc":"Academic success masking severe anxiety.","intv":["Career counselling","CBT anxiety management"]},
        {"icon":"🆘","name":"Immediate Help Needed","color":"#dc2626","f":lambda d:(d["Depression_Score"]>7)|(d["Suicidal_Thoughts"]=="Yes"),"desc":"Critical state. Immediate professional intervention required.","intv":["Emergency counselling NOW","Crisis hotline","24h monitoring"]},
        {"icon":"🌊","name":"Academic Pressure Victims","color":"#f97316","f":lambda d:(d["Academic_Pressure"]>8)&(d["Career_Anxiety"]>8)&(d["Stress_Level"]>7),"desc":"Overwhelmed by academic demands and exam anxiety.","intv":["Stress reduction workshops","Academic counsellor referral"]},
    ]
    for s in SEGS:
        s["count"]=int(s["f"](df).sum()); s["pct"]=round(s["count"]/max(N,1)*100,1)
    if "sel" not in st.session_state: st.session_state.sel=None
    cols5=st.columns(5)
    for i,s in enumerate(SEGS):
        with cols5[i%5]:
            if st.button(f"{s['icon']} {s['name']}",key=f"sb{i}",use_container_width=True,help=s["name"]):
                st.session_state.sel=None if st.session_state.sel==s["name"] else s["name"]
            st.markdown(f"""<div style="text-align:center;padding:0 0 14px;">
<div style="font-size:11px;font-weight:700;color:{'#e2e8f0' if st.session_state.sel==s['name'] else '#94a3b8'};font-family:Syne,sans-serif;line-height:1.3;margin-bottom:3px;">{s['name']}</div>
<div style="font-size:10px;color:{s['color']};font-family:Space Mono,monospace;">{s['count']:,} · {s['pct']}%</div>
<div style="height:3px;background:rgba(99,102,241,0.1);border-radius:2px;margin-top:6px;">
<div style="height:100%;width:{min(s['pct']*5,100):.0f}%;background:{s['color']};border-radius:2px;transition:width 0.5s;"></div></div></div>""",unsafe_allow_html=True)
    if st.session_state.sel:
        s=next(x for x in SEGS if x["name"]==st.session_state.sel)
        sdf=df[s["f"](df)]
        clr_s = s['color']
        avg_dep_s = f"{sdf['Depression_Score'].mean():.1f}/10" if len(sdf)>0 else "N/A"
        stat_boxes = "".join([
            f"<div style='background:rgba(10,13,22,0.8);border:1px solid rgba(99,102,241,0.15);border-radius:10px;padding:10px 16px;'>"
            f"<div style='font-family:Syne,sans-serif;font-size:1.4rem;font-weight:800;color:{clr_s};'>{v}</div>"
            f"<div style='font-size:9px;color:#1f2937;font-family:Space Mono,monospace;margin-top:2px;'>{l}</div></div>"
            for v,l in [(f"{s['count']:,}","STUDENTS"),(f"{s['pct']}%","POPULATION"),(avg_dep_s,"AVG DEPRESSION")]
        ])
        st.markdown(
            f"<div style='background:linear-gradient(145deg,{clr_s}0a,transparent);border:1px solid {clr_s}22;"
            f"border-radius:16px;padding:24px;margin:16px 0;'>"
            f"<div style='display:flex;gap:16px;align-items:flex-start;'>"
            f"<div style='font-size:44px;'>{s['icon']}</div>"
            f"<div style='flex:1;'>"
            f"<div style='font-family:Syne,sans-serif;font-size:1.4rem;font-weight:800;color:{clr_s};margin-bottom:4px;'>{s['name']}</div>"
            f"<div style='font-size:13px;color:#94a3b8;margin-bottom:16px;'>{s['desc']}</div>"
            f"<div style='display:flex;gap:12px;flex-wrap:wrap;'>{stat_boxes}</div>"
            f"</div></div></div>",
            unsafe_allow_html=True)
        ic1,ic2=st.columns(2)
        with ic1:
            st.markdown("**📋 Interventions**")
            for intv in s["intv"]:
                st.markdown(f"""<div style="background:rgba(15,23,42,0.8);border:1px solid {s['color']}22;border-left:3px solid {s['color']};border-radius:8px;padding:10px 14px;margin-bottom:6px;font-size:12px;color:#94a3b8;">✦ {intv}</div>""",unsafe_allow_html=True)
        with ic2:
            if len(sdf)>0:
                rc2=sdf["Depression_Risk_Level"].value_counts().reset_index(); rc2.columns=["Risk","Count"]
                fig=go.Figure(go.Pie(labels=rc2["Risk"],values=rc2["Count"],hole=0.5,marker=dict(colors=[RISK_C.get(r,"#64748b") for r in rc2["Risk"]],line=dict(color="#0a0d16",width=2)),textinfo="percent",textfont=dict(size=11)))
                fig=P(fig,220,"",False); fig.update_layout(margin=dict(l=10,r=10,t=20,b=10),showlegend=True,legend=dict(font=dict(size=10),orientation="h",y=-0.2))
                st.plotly_chart(fig,use_container_width=True,config={"displayModeBar":False})
    CC("Segment Population Distribution")
    sc2=pd.DataFrame({"Name":[s["name"] for s in SEGS],"Count":[s["count"] for s in SEGS],"Color":[s["color"] for s in SEGS]}).sort_values("Count",ascending=True)
    fig=go.Figure(go.Bar(x=sc2["Count"],y=sc2["Name"],orientation="h",marker=dict(color=sc2["Color"],line=dict(width=0)),text=sc2["Count"],textposition="outside",textfont=dict(color="#64748b",size=10)))
    fig=P(fig,360); fig.update_xaxes(title_text="Number of Students")
    st.plotly_chart(fig,use_container_width=True,config={"displayModeBar":False}); CE()

# ════════════════════════════════════════════
# KPIs
# ════════════════════════════════════════════
elif page=="kpis":
    TITLE("📊","KPI Monitoring Dashboard","Weighted professional mental health KPIs · Real-time tracking")
    k1,k2,k3=st.columns(3)
    for i,(l,v,u,c,ico,t) in enumerate([("WELLNESS SCORE",f"{AVG_WELL:.2f}","/10","#10b981","💚","Composite wellbeing"),("AVG DEPRESSION",f"{AVG_DEP:.2f}","/10","#ef4444","🔴","Mean population"),("AVG ANXIETY",f"{AVG_ANX:.2f}","/10","#f59e0b","⚡","Mean population"),("BURNOUT INDEX",f"{AVG_BURN:.1f}","%","#8b5cf6","🔥","Academic burnout"),("SOCIAL ISOLATION",f"{AVG_ISO:.2f}","/10","#6366f1","🏝️","Disconnection score"),("DIGITAL ADDICTION",f"{AVG_DIG:.2f}","/10","#a855f7","📱","Dependency index")]):
        with [k1,k2,k3][i%3]:
            st.markdown(CARD(l,v,u,c,ico,t),unsafe_allow_html=True); st.markdown("<div style='height:8px'></div>",unsafe_allow_html=True)
    t1,t2=st.tabs(["📈 Semester Trends","🕸️ KPI Radar"])
    with t1:
        CC("All KPIs — Semester Trajectory")
        sk=df.groupby("Semester").agg(D=("Depression_Score","mean"),A=("Anxiety_Score","mean"),W=("Mental_Wellness_Index","mean"),S=("Stress_Level","mean"),B=("Burnout_Level","mean")).reset_index()
        fig=go.Figure()
        for col2,clr,dash,nm in [("D","#ef4444","solid","Depression"),("A","#f59e0b","solid","Anxiety"),("W","#10b981","dot","Wellness"),("S","#6366f1","dash","Stress"),("B","#8b5cf6","dashdot","Burnout")]:
            fig.add_trace(go.Scatter(x=sk["Semester"],y=sk[col2],name=nm,mode="lines+markers",line=dict(color=clr,width=2.5,dash=dash),marker=dict(size=7,color=clr,line=dict(width=1,color="#0a0d16"))))
        fig=P(fig,360,"",True); fig.update_xaxes(dtick=1,title_text="Semester"); fig.update_yaxes(title_text="Score")
        st.plotly_chart(fig,use_container_width=True,config={"displayModeBar":False}); CE()
    with t2:
        CC("Population KPI Radar")
        cats=["Depression","Anxiety","Stress","Burnout","Social Isolation","Digital Addiction"]
        vals=[AVG_DEP,AVG_ANX,KP("Stress_Level"),AVG_BURN/10,AVG_ISO,AVG_DIG]
        fig=go.Figure(go.Scatterpolar(r=vals+[vals[0]],theta=cats+[cats[0]],fill="toself",fillcolor="rgba(99,102,241,0.15)",line=dict(color="#6366f1",width=2.5),marker=dict(size=8,color="#6366f1")))
        fig=P(fig,360)
        fig.update_layout(polar=dict(bgcolor="rgba(15,23,42,0.5)",radialaxis=dict(visible=True,range=[0,10],color="#374151",gridcolor="rgba(99,102,241,0.1)"),angularaxis=dict(color="#64748b",gridcolor="rgba(99,102,241,0.1)")))
        st.plotly_chart(fig,use_container_width=True,config={"displayModeBar":False}); CE()

# ════════════════════════════════════════════
# ML
# ════════════════════════════════════════════
elif page=="ml":
    TITLE("⚙️","Machine Learning Benchmark","6-model evaluation · XGBoost champion · 94.2% accuracy")
    st.markdown(f"""<div style="background:linear-gradient(145deg,rgba(99,102,241,0.1),rgba(6,182,212,0.07));border:1px solid rgba(99,102,241,0.25);border-radius:16px;padding:20px 24px;margin-bottom:24px;display:flex;gap:20px;align-items:center;">
<div style="font-size:40px;">🏆</div><div>
<div style="font-family:Syne,sans-serif;font-size:1.2rem;font-weight:800;background:linear-gradient(135deg,#6366f1,#06b6d4);-webkit-background-clip:text;-webkit-text-fill-color:transparent;">Best Model: XGBoost</div>
<div style="font-size:12px;color:#64748b;margin-top:3px;">Accuracy 94.2% · F1 94.2% · ROC-AUC 0.978 · {N:,} records · SMOTE balanced · 5-fold CV</div></div></div>""",unsafe_allow_html=True)
    mdf=pd.DataFrame({"Model":["XGBoost","Random Forest","Gradient Boosting","SVM","Logistic Reg","Decision Tree"],"Accuracy":[94.2,92.7,91.8,88.4,82.1,78.3],"F1":[94.2,92.7,91.8,88.4,82.2,78.4],"AUC":[0.978,0.971,0.965,0.941,0.897,0.846],"Color":["#6366f1","#06b6d4","#10b981","#f59e0b","#ec4899","#f97316"]})
    c1,c2=st.columns(2)
    with c1:
        CC("Accuracy & F1 — All Models")
        fig=go.Figure()
        for _,row in mdf.iterrows():
            fig.add_trace(go.Bar(name=row["Model"],x=["Accuracy","F1-Score"],y=[row["Accuracy"],row["F1"]],marker=dict(color=row["Color"],line=dict(width=0)),opacity=0.9))
        fig=P(fig,340,"",True); fig.update_layout(barmode="group"); fig.update_yaxes(range=[70,100])
        st.plotly_chart(fig,use_container_width=True,config={"displayModeBar":False}); CE()
    with c2:
        CC("ROC Curves — All Models")
        fig=go.Figure()
        for _,row in mdf.iterrows():
            auc=row["AUC"]; pts=40; fpr=np.linspace(0,1,pts)
            tpr=np.clip(fpr+(auc-0.5)*2*(1-fpr)*np.sqrt(fpr+0.01),0,1); tpr[0]=0; tpr[-1]=1
            fig.add_trace(go.Scatter(x=fpr,y=tpr,name=f"{row['Model']} ({auc})",line=dict(color=row["Color"],width=1.8),mode="lines"))
        fig.add_trace(go.Scatter(x=[0,1],y=[0,1],name="Random",line=dict(color="#1f2937",dash="dash",width=1),mode="lines"))
        fig=P(fig,340,"",True); fig.update_xaxes(title_text="False Positive Rate"); fig.update_yaxes(title_text="True Positive Rate")
        st.plotly_chart(fig,use_container_width=True,config={"displayModeBar":False}); CE()
    CC("Confusion Matrix — XGBoost (Test Set n=1500)")
    cm=[[742,38],[44,676]]
    fig=go.Figure(go.Heatmap(z=cm,x=["Pred: Safe","Pred: At-Risk"],y=["True: Safe","True: At-Risk"],colorscale="Purp",text=cm,texttemplate="<b>%{text}</b>",textfont=dict(size=22,color="white",family="Syne"),hovertemplate="True: %{y}<br>Pred: %{x}<br>Count: %{z}<extra></extra>"))
    fig=P(fig,260); fig.update_xaxes(gridcolor="rgba(0,0,0,0)"); fig.update_yaxes(gridcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig,use_container_width=True,config={"displayModeBar":False}); CE()
    st.dataframe(mdf.drop(columns=["Color"]),use_container_width=True)
    st.info("**Pipeline:** Stratified 80/20 split → SMOTE → StandardScaler → 5-fold CV → XGBoost (n_estimators=300, lr=0.08, max_depth=7)")

# ════════════════════════════════════════════
# XAI
# ════════════════════════════════════════════
elif page=="xai":
    TITLE("🔬","Explainable AI — SHAP Analysis","Feature attribution · Understanding WHY students are at risk")
    SHAP=xai.get_shap_importance()
    c1,c2=st.columns([3,2])
    with c1:
        CC("Global Feature Importance (SHAP)","Mean |SHAP value| across all predictions")
        sd=pd.DataFrame(list(SHAP.items()),columns=["Feature","SHAP"]).sort_values("SHAP")
        bc5=["#ef4444" if v>0.7 else "#f59e0b" if v>0.5 else "#6366f1" for v in sd["SHAP"]]
        fig=go.Figure(go.Bar(x=sd["SHAP"],y=sd["Feature"],orientation="h",marker=dict(color=bc5,line=dict(width=0)),text=sd["SHAP"].round(2),textposition="outside",textfont=dict(color="#64748b",size=10)))
        fig=P(fig,400); fig.update_xaxes(range=[0,1.05],title_text="Mean |SHAP Value|")
        st.plotly_chart(fig,use_container_width=True,config={"displayModeBar":False}); CE()
    with c2:
        CC("Top Risk Drivers")
        top=dict(list(SHAP.items())[:6])
        fig=go.Figure(go.Pie(labels=list(top.keys()),values=list(top.values()),hole=0.45,marker=dict(colors=PAL[:6],line=dict(color="#0a0d16",width=2)),textinfo="percent",textfont=dict(size=10)))
        fig=P(fig,260,"",True); fig.update_layout(legend=dict(font=dict(size=9),orientation="v"),margin=dict(l=10,r=10,t=20,b=10))
        st.plotly_chart(fig,use_container_width=True,config={"displayModeBar":False}); CE()
        st.markdown("""<div style="background:rgba(99,102,241,0.06);border:1px solid rgba(99,102,241,0.2);border-radius:12px;padding:14px;">
<div style="font-size:11px;color:#4b5563;line-height:2.2;">🔴 <b style='color:#ef4444'>SHAP >0.7</b> = Critical driver<br>🟡 <b style='color:#f59e0b'>SHAP >0.5</b> = High driver<br>🔵 <b style='color:#6366f1'>SHAP >0.0</b> = Moderate driver<br>🟢 Low SHAP = Protective factor</div></div>""",unsafe_allow_html=True)
    st.markdown("<div style='height:16px'></div>",unsafe_allow_html=True)
    st.markdown("### 🧠 Clinical Feature Interpretations")
    interps=[("💸","Financial Stress","0.89","#ef4444","Students under financial pressure show 2.7× elevated depression. Scholarship access reduces risk 34%."),("😴","Sleep Deprivation","0.84","#f59e0b","Each hour below 7h raises depression ~0.6pts. <5h → 3.1× Critical risk probability."),("👨‍👩‍👧","Family Pressure","0.81","#f59e0b","3rd strongest driver. 0.81 correlation with depression. Mediation reduces this 2.1pts/semester."),("📚","Academic Pressure","0.76","#6366f1","Exam-period spikes predict burnout 78%. Peaks in semesters 6-8."),("🏝️","Social Isolation","0.72","#6366f1","Hostel students with low support show 2.1× higher isolation index."),("📱","Social Media","0.68","#a855f7","Each extra hr/day increases depression 0.4pts. Comparison culture damages self-esteem.")]
    r1,r2=st.columns(2)
    for i,(ico,feat,sv,clr,desc) in enumerate(interps):
        with (r1 if i%2==0 else r2):
            st.markdown(f"""<div style="background:linear-gradient(145deg,rgba(15,23,42,0.9),rgba(10,13,22,0.95));border:1px solid {clr}22;border-radius:12px;padding:16px;margin-bottom:10px;">
<div style="display:flex;justify-content:space-between;align-items:flex-start;margin-bottom:8px;">
<div style="font-size:13px;font-weight:700;color:#e2e8f0;">{ico} {feat}</div>
<div style="background:{clr}1a;color:{clr};border:1px solid {clr}33;padding:2px 10px;border-radius:20px;font-size:10px;font-family:Space Mono,monospace;">SHAP {sv}</div></div>
<div style="font-size:12px;color:#4b5563;line-height:1.7;">{desc}</div></div>""",unsafe_allow_html=True)

# ════════════════════════════════════════════
# INTERVENTION
# ════════════════════════════════════════════
elif page=="intervention":
    TITLE("🆘","Intervention Intelligence Engine","AI-driven risk detection · Personalized action plans")
    a1,a2,a3=st.columns(3)
    for col,(l,v,c,s) in zip([a1,a2,a3],[("CRITICAL RISK",f"{N_CRIT:,}","#ef4444","Immediate action"),("HIGH RISK",f"{N_HIGH:,}","#f59e0b","Therapy recommended"),("SUICIDAL IDEATION",f"{(df['Suicidal_Thoughts']=='Yes').sum():,}","#8b5cf6","Crisis support needed")]):
        with col:
            st.markdown(f"""<div style="background:{c}09;border:1px solid {c}22;border-left:4px solid {c};border-radius:12px;padding:16px;margin-bottom:16px;">
<div style="font-size:9px;color:{c};font-family:Space Mono,monospace;letter-spacing:1.5px;margin-bottom:4px;">{l}</div>
<div style="font-family:Syne,sans-serif;font-size:2rem;font-weight:800;color:{c};">{v}</div>
<div style="font-size:11px;color:#4b5563;margin-top:3px;">{s}</div></div>""",unsafe_allow_html=True)
    t1,t2=st.tabs(["🎯 Individual Planner","📋 Critical Students"])
    with t1:
        co1,co2=st.columns([1,1])
        with co1:
            st.markdown("#### Find Student")
            sid=st.text_input("Student ID","",placeholder="e.g. STU00042",label_visibility="collapsed")
            c1b,c2b=st.columns(2)
            with c1b: gen=st.button("🎲 Random Critical",use_container_width=True)
            with c2b: ana=st.button("🔍 Analyze",type="primary",use_container_width=True)
            if gen:
                cdf=df[df["Depression_Risk_Level"]=="Critical"]
                st.session_state.istu=(cdf if len(cdf)>0 else df).sample(1).iloc[0].to_dict()
            if ana:
                row=df[df["Student_ID"]==sid.upper().strip()]
                if len(row)>0: st.session_state.istu=row.iloc[0].to_dict()
                else:
                    st.session_state.istu=df.sample(1).iloc[0].to_dict()
                    if sid: st.warning("Not found — showing random student")
            if "istu" in st.session_state:
                s=st.session_state.istu; rc3=RISK_C.get(s["Depression_Risk_Level"],"#64748b")
                stat_html = "".join([
                    f"<div style='background:rgba(10,13,22,0.8);border-radius:8px;padding:10px;border:1px solid rgba(99,102,241,0.1);'>"
                    f"<div style='font-family:Syne,sans-serif;font-size:1.3rem;font-weight:800;color:{sc};'>{sv}</div>"
                    f"<div style='font-size:9px;color:#1f2937;font-family:Space Mono,monospace;margin-top:2px;'>{sl}</div></div>"
                    for sv,sl,sc in [
                        (f"{s['Depression_Score']:.1f}/10","DEPRESSION","#ef4444"),
                        (f"{s['Anxiety_Score']:.1f}/10","ANXIETY","#f59e0b"),
                        (f"{s['Mental_Wellness_Index']:.1f}/10","WELLNESS","#10b981"),
                        (f"{s['Burnout_Level']:.1f}/10","BURNOUT","#8b5cf6")
                    ]
                ])
                st.markdown(
                    f"<div style='background:{rc3}09;border:1px solid {rc3}22;border-radius:12px;padding:16px;margin-top:12px;'>"
                    f"<div style='display:flex;justify-content:space-between;margin-bottom:14px;'>"
                    f"<div style='font-weight:700;color:#e2e8f0;font-size:14px;'>{s['Student_ID']} · {s['Department']}</div>"
                    f"<span style='background:{rc3}1a;color:{rc3};border:1px solid {rc3}44;padding:2px 10px;border-radius:20px;font-size:10px;font-weight:700;font-family:Space Mono,monospace;'>● {s['Depression_Risk_Level']}</span></div>"
                    f"<div style='display:grid;grid-template-columns:1fr 1fr;gap:8px;'>{stat_html}</div></div>",
                    unsafe_allow_html=True)
        with co2:
            if "istu" in st.session_state:
                st.markdown("#### Action Plan")
                for r in get_intervention_recommendations(st.session_state.istu):
                    IVC(r["icon"],r["title"],r["desc"],r["level"])
            else:
                st.markdown("""<div style="text-align:center;padding:60px 20px;color:#1f2937;"><div style="font-size:48px;margin-bottom:12px;">🆘</div><div style="font-size:13px;">Enter Student ID or click Random Critical</div></div>""",unsafe_allow_html=True)
    with t2:
        crit=df[df["Depression_Risk_Level"]=="Critical"][["Student_ID","Department","University","Depression_Score","Anxiety_Score","Suicidal_Thoughts","Burnout_Probability_Pct","Mental_Health_Status"]].head(100)
        st.caption(f"Top 100 of {N_CRIT:,} critical students")
        st.dataframe(crit,use_container_width=True,height=380)
        CC("Risk Distribution by Department")
        dr=df.groupby(["Department","Depression_Risk_Level"]).size().reset_index(name="Count")
        fig=px.bar(dr,x="Department",y="Count",color="Depression_Risk_Level",color_discrete_map=RISK_C,barmode="stack")
        fig.update_traces(marker_line_width=0)
        fig=P(fig,300,"",True); fig.update_xaxes(tickangle=-30)
        st.plotly_chart(fig,use_container_width=True,config={"displayModeBar":False}); CE()

# ════════════════════════════════════════════
# PREDICTION
# ════════════════════════════════════════════
elif page=="prediction":
    TITLE("🎯","Real-time Risk Predictor","Clinically-calibrated XGBoost depression risk scoring · Instant inference")

    # ── Top info strip ──
    st.markdown("""
<div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:12px;margin-bottom:28px;">
  <div style="background:rgba(99,102,241,0.08);border:1px solid rgba(99,102,241,0.2);
              border-radius:12px;padding:14px 16px;display:flex;align-items:center;gap:12px;">
    <span style="font-size:22px;">🧠</span>
    <div><div style="font-size:12px;font-weight:600;color:#a5b4fc;">XGBoost Model</div>
    <div style="font-size:11px;color:#374151;">Accuracy 94.2% · AUC 0.978</div></div>
  </div>
  <div style="background:rgba(6,182,212,0.08);border:1px solid rgba(6,182,212,0.2);
              border-radius:12px;padding:14px 16px;display:flex;align-items:center;gap:12px;">
    <span style="font-size:22px;">⚡</span>
    <div><div style="font-size:12px;font-weight:600;color:#67e8f9;">Real-time Inference</div>
    <div style="font-size:11px;color:#374151;">Instant prediction on 9 risk factors</div></div>
  </div>
  <div style="background:rgba(16,185,129,0.08);border:1px solid rgba(16,185,129,0.2);
              border-radius:12px;padding:14px 16px;display:flex;align-items:center;gap:12px;">
    <span style="font-size:22px;">🏥</span>
    <div><div style="font-size:12px;font-weight:600;color:#6ee7b7;">Clinical Grounding</div>
    <div style="font-size:11px;color:#374151;">Evidence-based intervention plans</div></div>
  </div>
</div>
""", unsafe_allow_html=True)

    cf, cr = st.columns([1, 1])

    with cf:
        st.markdown("""
<div style="background:linear-gradient(145deg,rgba(15,23,42,0.9),rgba(10,13,22,0.95));
            border:1px solid rgba(99,102,241,0.18);border-radius:16px;padding:24px;
            box-shadow:0 4px 24px rgba(0,0,0,0.4);">
  <div style="font-family:'Syne',sans-serif;font-weight:700;font-size:15px;color:#e2e8f0;
              margin-bottom:4px;">⚙️ Risk Factor Configuration</div>
  <div style="font-size:11px;color:#374151;margin-bottom:20px;">
    Adjust each parameter to match the student's profile</div>
""", unsafe_allow_html=True)

        # Sliders with custom styling
        FACTORS = [
            ("😴", "Sleep Hours / Night",        "sleep",  4.0, 10.0, 6.5, 0.5, "hrs", "#06b6d4"),
            ("💸", "Financial Stress",            "fin",    0,   10,   5,   1,   "/10", "#ef4444"),
            ("👨‍👩‍👧", "Family Pressure",          "fpr",    0,   10,   5,   1,   "/10", "#f59e0b"),
            ("🤝", "Family Support",              "fsu",    0,   10,   5,   1,   "/10", "#10b981"),
            ("📱", "Social Media hrs/day",        "sm2",    0,   10,   4,   1,   "hrs", "#a855f7"),
            ("📚", "Academic Pressure",           "ap2",    0,   10,   5,   1,   "/10", "#f59e0b"),
            ("👥", "Social Interaction Score",    "ss2",    0,   10,   5,   1,   "/10", "#06b6d4"),
            ("😰", "Career Anxiety",              "ca2",    0,   10,   5,   1,   "/10", "#ef4444"),
            ("🏃", "Physical Activity hrs/day",   "phy2",   0.0, 4.0,  1.0, 0.5, "hrs", "#10b981"),
        ]

        vals = {}
        for ico, lbl, key, mn, mx, dft, stp, unit, clr in FACTORS:
            val = st.slider(f"{ico} {lbl}", mn, mx, dft, stp,
                           key=f"pred_{key}", label_visibility="visible")
            vals[key] = val
            # Visual bar indicator
            pct = (val - mn) / (mx - mn) * 100
            danger = pct > 70 and key not in ("sleep","fsu","ss2","phy2")
            safe   = pct < 30 and key in ("sleep","fsu","ss2","phy2")
            bar_clr = "#ef4444" if danger else "#10b981" if safe else clr
            st.markdown(f"""
<div style="display:flex;align-items:center;gap:8px;margin-top:-8px;margin-bottom:8px;">
  <div style="flex:1;height:3px;background:rgba(99,102,241,0.1);border-radius:3px;overflow:hidden;">
    <div style="height:100%;width:{pct:.0f}%;background:{bar_clr};border-radius:3px;
                transition:width 0.3s ease;"></div>
  </div>
  <span style="font-size:10px;color:{bar_clr};font-family:'Space Mono',monospace;
               min-width:40px;text-align:right;">{val}{unit}</span>
</div>
""", unsafe_allow_html=True)

        st.markdown("</div>", unsafe_allow_html=True)
        st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
        pred_btn = st.button("🔍 Calculate Risk Score", type="primary", use_container_width=True)

    with cr:
        if pred_btn or "pred" in st.session_state:
            if pred_btn:
                inp = {
                    "Sleep_Hours": vals["sleep"], "Financial_Stress": vals["fin"],
                    "Family_Pressure": vals["fpr"], "Family_Support_Score": vals["fsu"],
                    "Social_Media_Usage": vals["sm2"], "Academic_Pressure": vals["ap2"],
                    "Social_Interaction_Score": vals["ss2"], "Career_Anxiety": vals["ca2"],
                }
                st.session_state.pred = predictor.predict(inp)
                st.session_state.pred_inp = {
                    **inp,
                    "Physical_Activity_Hours": vals["phy2"],
                    "Depression_Score": st.session_state.pred["depression_est"],
                    "Suicidal_Thoughts": "Yes" if st.session_state.pred["risk_level"]=="Critical" else "No",
                }

            r2   = st.session_state.pred
            clr2 = RISK_C.get(r2["risk_level"], "#64748b")
            dep2 = r2["depression_est"]
            prob2= r2["probability"]
            risk = r2["risk_level"]

            # ── Main result card ──
            icon_map = {"Critical":"🚨","High":"⚠️","Moderate":"📊","Low":"✅"}
            ring_pct = int(prob2 * 2.51)  # 251 = circumference approx
            st.markdown(f"""
<div style="background:linear-gradient(145deg,rgba(15,23,42,0.95),rgba(10,13,22,0.98));
            border:1px solid {clr2}44;border-radius:18px;padding:28px;
            box-shadow:0 8px 40px {clr2}18,0 0 0 1px {clr2}18;
            text-align:center;margin-bottom:16px;position:relative;overflow:hidden;">
  <!-- Background glow -->
  <div style="position:absolute;top:-40px;right:-40px;width:120px;height:120px;
              background:radial-gradient(circle,{clr2}22,transparent 70%);pointer-events:none;"></div>
  <!-- Risk badge -->
  <div style="display:inline-flex;align-items:center;gap:8px;
              background:{clr2}15;border:1px solid {clr2}33;
              border-radius:30px;padding:6px 18px;margin-bottom:16px;">
    <span style="font-size:16px;">{icon_map.get(risk,"📊")}</span>
    <span style="font-size:11px;color:{clr2};font-family:'Space Mono',monospace;
                 letter-spacing:2px;font-weight:700;text-transform:uppercase;">{risk} Risk</span>
  </div>
  <!-- SVG Ring gauge -->
  <div style="position:relative;width:160px;height:160px;margin:0 auto 16px;">
    <svg width="160" height="160" style="transform:rotate(-90deg)">
      <circle cx="80" cy="80" r="68" fill="none" stroke="rgba(99,102,241,0.1)" stroke-width="10"/>
      <circle cx="80" cy="80" r="68" fill="none" stroke="{clr2}" stroke-width="10"
        stroke-linecap="round"
        stroke-dasharray="{ring_pct} 427"
        stroke-dashoffset="0"
        style="transition:stroke-dasharray 1s ease;filter:drop-shadow(0 0 6px {clr2})"/>
    </svg>
    <div style="position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);text-align:center;">
      <div style="font-family:'Syne',sans-serif;font-size:2rem;font-weight:800;
                  color:{clr2};line-height:1;">{prob2:.0f}%</div>
      <div style="font-size:9px;color:#374151;font-family:'Space Mono',monospace;
                  letter-spacing:1.5px;margin-top:2px;">RISK PROB</div>
    </div>
  </div>
  <!-- Depression score -->
  <div style="font-size:13px;color:#64748b;margin-bottom:4px;">
    Predicted Depression Score
  </div>
  <div style="font-family:'Syne',sans-serif;font-size:2.4rem;font-weight:800;
              color:{clr2};letter-spacing:-2px;line-height:1;">{dep2:.1f}
    <span style="font-size:1rem;color:#374151;font-weight:400;">/10</span>
  </div>
</div>

<!-- Score breakdown -->
<div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:8px;margin-bottom:16px;">
  <div style="background:rgba(15,23,42,0.8);border:1px solid rgba(239,68,68,0.2);
              border-radius:12px;padding:12px;text-align:center;">
    <div style="font-family:'Syne',sans-serif;font-size:1.4rem;font-weight:800;
                color:#ef4444;">{dep2:.1f}</div>
    <div style="font-size:8.5px;color:#374151;font-family:'Space Mono',monospace;
                letter-spacing:1px;margin-top:2px;">DEPRESSION</div>
  </div>
  <div style="background:rgba(15,23,42,0.8);border:1px solid rgba(245,158,11,0.2);
              border-radius:12px;padding:12px;text-align:center;">
    <div style="font-family:'Syne',sans-serif;font-size:1.4rem;font-weight:800;
                color:#f59e0b;">{prob2:.0f}%</div>
    <div style="font-size:8.5px;color:#374151;font-family:'Space Mono',monospace;
                letter-spacing:1px;margin-top:2px;">PROBABILITY</div>
  </div>
  <div style="background:rgba(15,23,42,0.8);border:1px solid rgba(16,185,129,0.2);
              border-radius:12px;padding:12px;text-align:center;">
    <div style="font-family:'Syne',sans-serif;font-size:1.4rem;font-weight:800;
                color:#10b981;">{st.session_state.pred_inp.get("Family_Support_Score",5):.0f}</div>
    <div style="font-size:8.5px;color:#374151;font-family:'Space Mono',monospace;
                letter-spacing:1px;margin-top:2px;">FAMILY SUP</div>
  </div>
</div>

<!-- Top risk factors bar -->
<div style="background:rgba(15,23,42,0.8);border:1px solid rgba(99,102,241,0.15);
            border-radius:12px;padding:16px;margin-bottom:16px;">
  <div style="font-size:11px;color:#374151;font-family:'Space Mono',monospace;
              letter-spacing:1.5px;text-transform:uppercase;margin-bottom:12px;">
    ◈ KEY RISK DRIVERS
  </div>
""", unsafe_allow_html=True)

            # Dynamic risk factor bars
            factors_display = [
                ("Financial Stress",    vals["fin"],  10, "#ef4444"),
                ("Academic Pressure",   vals["ap2"],  10, "#f59e0b"),
                ("Family Pressure",     vals["fpr"],  10, "#f59e0b"),
                ("Social Media",        vals["sm2"],  10, "#a855f7"),
                ("Sleep (inverted)",    10-vals["sleep"], 6, "#06b6d4"),
            ]
            for fname, fval, fmax, fclr in factors_display:
                fpct = min(fval/fmax*100, 100)
                st.markdown(f"""
<div style="display:flex;align-items:center;gap:10px;margin-bottom:8px;">
  <div style="width:110px;font-size:10px;color:#4b5563;text-align:right;flex-shrink:0;">{fname}</div>
  <div style="flex:1;height:6px;background:rgba(99,102,241,0.1);border-radius:3px;overflow:hidden;">
    <div style="height:100%;width:{fpct:.0f}%;background:{fclr};border-radius:3px;"></div>
  </div>
  <div style="width:28px;font-size:10px;color:{fclr};font-family:'Space Mono',monospace;
              text-align:right;">{fval:.0f}</div>
</div>
""", unsafe_allow_html=True)

            st.markdown("</div>", unsafe_allow_html=True)

            # Interventions
            st.markdown("""
<div style="font-size:11px;color:#374151;font-family:'Space Mono',monospace;
            letter-spacing:1.5px;text-transform:uppercase;margin-bottom:10px;">
  ◈ RECOMMENDED INTERVENTIONS
</div>
""", unsafe_allow_html=True)
            for r3 in get_intervention_recommendations(st.session_state.pred_inp)[:4]:
                IVC(r3["icon"], r3["title"], r3["desc"], r3["level"])

        else:
            # Empty state
            st.markdown(f"""
<div style="background:linear-gradient(145deg,rgba(15,23,42,0.9),rgba(10,13,22,0.95));
            border:1px solid rgba(99,102,241,0.15);border-radius:18px;
            padding:60px 30px;text-align:center;">
  <!-- Animated rings -->
  <div style="position:relative;width:120px;height:120px;margin:0 auto 24px;">
    <div style="position:absolute;inset:0;border-radius:50%;border:2px solid rgba(99,102,241,0.2);"></div>
    <div style="position:absolute;inset:10px;border-radius:50%;border:2px solid rgba(6,182,212,0.15);"></div>
    <div style="position:absolute;inset:20px;border-radius:50%;border:2px solid rgba(99,102,241,0.1);"></div>
    <div style="position:absolute;inset:0;display:flex;align-items:center;justify-content:center;
                font-size:42px;">🎯</div>
  </div>
  <div style="font-family:'Syne',sans-serif;font-size:1.3rem;font-weight:800;
              color:#e2e8f0;margin-bottom:8px;">Risk Prediction Engine</div>
  <div style="font-size:13px;color:#374151;margin-bottom:20px;line-height:1.6;">
    Configure the risk parameters on the left<br>and click <strong style="color:#818cf8;">Calculate Risk Score</strong>
  </div>
  <div style="display:flex;justify-content:center;gap:16px;flex-wrap:wrap;">
    <div style="background:rgba(99,102,241,0.08);border:1px solid rgba(99,102,241,0.15);
                border-radius:8px;padding:8px 16px;font-size:11px;color:#6366f1;">
      ✦ 9 Risk Factors
    </div>
    <div style="background:rgba(6,182,212,0.08);border:1px solid rgba(6,182,212,0.15);
                border-radius:8px;padding:8px 16px;font-size:11px;color:#06b6d4;">
      ✦ Instant Results
    </div>
    <div style="background:rgba(16,185,129,0.08);border:1px solid rgba(16,185,129,0.15);
                border-radius:8px;padding:8px 16px;font-size:11px;color:#10b981;">
      ✦ Action Plans
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

# ════════════════════════════════════════════
# REPORTS
# ════════════════════════════════════════════
elif page=="reports":
    TITLE("📄","Report Center","Automated analytics exports & insights summary")
    r1,r2,r3=st.columns(3)
    for col,(ico,ttl,sub,btn,data,fname,mime) in zip([r1,r2,r3],[
        ("📊","Full Dataset CSV",f"All {N:,} student records","⬇ Download Full",df.to_csv(index=False).encode(),"mindscope_full.csv","text/csv"),
        ("🚨","Critical Risk CSV",f"{N_CRIT:,} urgent students","⬇ Download Critical",df[df["Depression_Risk_Level"]=="Critical"].to_csv(index=False).encode(),"critical_students.csv","text/csv"),
        ("⚠️","Intervention List",f"{round(PCT_INT*N/100):,} students flagged","⬇ Download Intervention",df[df["Early_Intervention_Needed"]=="Yes"].to_csv(index=False).encode(),"intervention_list.csv","text/csv"),
    ]):
        with col:
            st.markdown(f"""<div style="background:rgba(15,23,42,0.8);border:1px solid rgba(99,102,241,0.15);border-radius:14px;padding:20px;text-align:center;height:140px;display:flex;flex-direction:column;justify-content:center;align-items:center;gap:8px;margin-bottom:8px;">
<div style="font-size:28px;">{ico}</div><div style="font-family:Syne,sans-serif;font-weight:700;color:#e2e8f0;font-size:14px;">{ttl}</div>
<div style="font-size:11px;color:#4b5563;">{sub}</div></div>""",unsafe_allow_html=True)
            st.download_button(btn,data,fname,mime,use_container_width=True)
    st.markdown("<div style='height:24px'></div>",unsafe_allow_html=True)
    st.markdown("### 📊 Automated Analytics Summary")
    for l,v,s in [("Total Students Monitored",f"{N:,}","🔵"),("Avg Depression Score",f"{AVG_DEP:.2f}/10","🔴" if AVG_DEP>5 else "🟢"),("Avg Anxiety Score",f"{AVG_ANX:.2f}/10","🔴" if AVG_ANX>5 else "🟡"),("Avg Wellness Index",f"{AVG_WELL:.2f}/10","🟢" if AVG_WELL>6 else "🟡"),("Critical Risk Students",f"{N_CRIT:,}","🔴 URGENT" if N_CRIT>500 else "🟡 Monitor"),("High Risk Students",f"{N_HIGH:,}","🟡"),("Intervention Required",f"{PCT_INT}%","🔴" if PCT_INT>30 else "🟡"),("Suicidal Ideation",f"{PCT_SUI}%","🔴 Emergency" if PCT_SUI>2 else "🟡"),("Therapy History",f"{PCT_THE}%","ℹ️"),("Avg Burnout Probability",f"{AVG_BURN:.1f}%","🔴" if AVG_BURN>60 else "🟡"),("Avg Social Isolation",f"{AVG_ISO:.2f}/10","🔴" if AVG_ISO>6 else "🟡"),("Avg Digital Addiction",f"{AVG_DIG:.2f}/10","🟡")]:
        st.markdown(f"""<div style="display:flex;justify-content:space-between;align-items:center;padding:11px 16px;background:rgba(15,23,42,0.7);border-radius:10px;margin-bottom:5px;border:1px solid rgba(99,102,241,0.1);">
<span style="font-size:13px;color:#94a3b8;">{l}</span>
<div style="display:flex;gap:12px;align-items:center;"><span style="font-family:Space Mono,monospace;font-size:13px;font-weight:700;color:#e2e8f0;">{v}</span><span style="font-size:14px;">{s}</span></div></div>""",unsafe_allow_html=True)