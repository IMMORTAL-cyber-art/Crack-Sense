"""
Crack Sense — Structural Layout & Theme System.
Complete visual redesign: fixed sidebar, top header, content container, custom navigation.
"""

import base64
from functools import lru_cache
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
_LOGO_PATH = PROJECT_ROOT / "assets" / "svit_logo.png"
_EMBLEM_PATH = PROJECT_ROOT / "assets" / "svit_emblem.png"


@lru_cache(maxsize=4)
def _emblem_data_uri(path_str: str, mtime_ns: int, size: int) -> str:
    """Embed the original logo file bytes unchanged (no cropping or resizing)."""
    path = Path(path_str)
    mime = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
        ".svg": "image/svg+xml",
    }.get(path.suffix.lower())
    if mime is None:
        raise ValueError(f"Unsupported logo format: {path.suffix}")
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def _college_emblem_data_uri() -> str:
    """Use the original SVIT logo (assets/svit_logo.png) as-is; CSS preserves aspect ratio."""
    for path in (_LOGO_PATH, _EMBLEM_PATH):
        try:
            if path.is_file():
                stat = path.stat()
                return _emblem_data_uri(str(path), stat.st_mtime_ns, stat.st_size)
        except Exception:
            return ""
    return ""


def get_theme_palette(theme_mode: str) -> dict[str, str]:
    """Return color tokens for Dark or Light mode."""
    if theme_mode == "Light":
        return {
            "bg": "#F8FAFC",
            "surface": "#FFFFFF",
            "surface_alt": "#F1F5F9",
            "surface_elevated": "#FFFFFF",
            "border": "#E2E8F0",
            "border_strong": "#CBD5E1",
            "text": "#0F172A",
            "text_secondary": "#475569",
            "muted": "#94A3B8",
            "accent": "#0D9488",
            "accent_hover": "#0F766E",
            "accent_soft": "rgba(13, 148, 136, 0.10)",
            "accent_glow": "rgba(13, 148, 136, 0.20)",
            "blue": "#2563EB",
            "blue_soft": "rgba(37, 99, 235, 0.10)",
            "success": "#059669",
            "success_bg": "rgba(5, 150, 105, 0.10)",
            "success_border": "rgba(5, 150, 105, 0.30)",
            "danger": "#DC2626",
            "danger_bg": "rgba(220, 38, 38, 0.10)",
            "danger_border": "rgba(220, 38, 38, 0.30)",
            "warning": "#D97706",
            "warning_bg": "rgba(217, 119, 6, 0.10)",
            "warning_border": "rgba(217, 119, 6, 0.30)",
            "info": "#2563EB",
            "info_bg": "rgba(37, 99, 235, 0.10)",
            "info_border": "rgba(37, 99, 235, 0.30)",
            "sidebar_bg": "#F1F5F9",
            "sidebar_border": "#E2E8F0",
            "input_bg": "#FFFFFF",
            "input_border": "#D1D5DB",
            "input_focus": "#0D9488",
            "code_bg": "#F1F5F9",
            "table_header": "#F8FAFC",
            "table_row_alt": "#F8FAFC",
            "shadow": "0 1px 3px rgba(15, 23, 42, 0.08), 0 1px 2px rgba(15, 23, 42, 0.06)",
            "shadow_hover": "0 4px 12px rgba(15, 23, 42, 0.12), 0 2px 4px rgba(15, 23, 42, 0.08)",
            "shadow_card": "0 1px 2px rgba(15, 23, 42, 0.05)",
            "header_bg": "#FFFFFF",
            "header_border": "#E2E8F0",
            "nav_active_bg": "#0D9488",
            "nav_active_text": "#FFFFFF",
            "nav_hover_bg": "#F1F5F9",
            "nav_text": "#475569",
        }

    return {
        "bg": "#0B1120",
        "surface": "#111827",
        "surface_alt": "#1E293B",
        "surface_elevated": "#1F2A3E",
        "border": "#2D3A4F",
        "border_strong": "#3D4B63",
        "text": "#F1F5F9",
        "text_secondary": "#94A3B8",
        "muted": "#64748B",
        "accent": "#14B8A6",
        "accent_hover": "#0D9488",
        "accent_soft": "rgba(20, 184, 166, 0.12)",
        "accent_glow": "rgba(20, 184, 166, 0.25)",
        "blue": "#3B82F6",
        "blue_soft": "rgba(59, 130, 246, 0.12)",
        "success": "#10B981",
        "success_bg": "rgba(16, 185, 129, 0.12)",
        "success_border": "rgba(16, 185, 129, 0.35)",
        "danger": "#EF4444",
        "danger_bg": "rgba(239, 68, 68, 0.12)",
        "danger_border": "rgba(239, 68, 68, 0.35)",
        "warning": "#F59E0B",
        "warning_bg": "rgba(245, 158, 11, 0.12)",
        "warning_border": "rgba(245, 158, 11, 0.35)",
        "info": "#3B82F6",
        "info_bg": "rgba(59, 130, 246, 0.12)",
        "info_border": "rgba(59, 130, 246, 0.35)",
        "sidebar_bg": "#080E1A",
        "sidebar_border": "#1A2335",
        "input_bg": "#1E293B",
        "input_border": "#3D4B63",
        "input_focus": "#14B8A6",
        "code_bg": "#0F172A",
        "table_header": "#1E293B",
        "table_row_alt": "#162033",
        "shadow": "0 1px 3px rgba(0, 0, 0, 0.3), 0 1px 2px rgba(0, 0, 0, 0.2)",
        "shadow_hover": "0 8px 24px rgba(0, 0, 0, 0.35), 0 4px 8px rgba(0, 0, 0, 0.2)",
        "shadow_card": "0 1px 2px rgba(0, 0, 0, 0.2)",
        "header_bg": "#0F172A",
        "header_border": "#1E293B",
        "nav_active_bg": "rgba(20, 184, 166, 0.18)",
        "nav_active_text": "#14B8A6",
        "nav_hover_bg": "rgba(20, 184, 166, 0.08)",
        "nav_text": "#94A3B8",
    }


def apply_theme(theme_mode: str = "Dark") -> dict[str, str]:
    """Inject complete structural layout CSS for Crack Sense."""
    p = get_theme_palette(theme_mode)

    st.markdown(
        f"""
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

            :root {{
                --font-sans: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
                --radius-sm: 6px;
                --radius: 10px;
                --radius-lg: 14px;
                --transition: 150ms ease;
                --transition-slow: 250ms ease;
                --sidebar-width: 280px;
                --sidebar-collapsed-width: 72px;
                --header-height: 64px;
                --content-max-width: 1280px;
                --content-padding: 2rem;
            }}

            /* ===== ROOT ===== */
            .stApp {{
                background-color: {p['bg']};
                color: {p['text']};
                font-family: var(--font-sans);
            }}

            /* Hide default Streamlit chrome */
            #MainMenu {{ visibility: hidden; }}
            header[data-testid="stHeader"] {{ background: transparent; height: 0 !important; }}
            .stDeployButton {{ display: none !important; }}

            /* ===== SIDEBAR STRUCTURE ===== */
            section[data-testid="stSidebar"] {{
                background-color: {p['sidebar_bg']};
                border-right: 1px solid {p['sidebar_border']};
                min-width: var(--sidebar-width) !important;
                max-width: var(--sidebar-width) !important;
                width: var(--sidebar-width) !important;
                padding-top: 0 !important;
                padding-bottom: 0 !important;
            }}

            section[data-testid="stSidebar"] > div:first-child {{
                padding: 0 !important;
                width: 100%;
            }}

            section[data-testid="stSidebar"] * {{
                color: {p['text']};
            }}

            /* Sidebar brand header */
            .cs-sidebar-brand {{
                display: flex;
                align-items: center;
                gap: 0.75rem;
                padding: 1.25rem 1.5rem;
                border-bottom: 1px solid {p['sidebar_border']};
                background: linear-gradient(180deg, {p['sidebar_bg']} 0%, {p['surface']} 100%);
            }}

            .cs-sidebar-brand-icon {{
                width: 36px;
                height: 36px;
                border-radius: 10px;
                background: linear-gradient(135deg, {p['accent']}, {p['blue']});
                display: flex;
                align-items: center;
                justify-content: center;
                font-size: 1.25rem;
                font-weight: 700;
                color: white;
                flex-shrink: 0;
            }}

            .cs-sidebar-brand-text {{
                display: flex;
                flex-direction: column;
                gap: 0.1rem;
                min-width: 0;
            }}

            .cs-sidebar-brand-title {{
                font-size: 1.1rem;
                font-weight: 800;
                letter-spacing: -0.02em;
                color: {p['text']};
                white-space: nowrap;
                overflow: hidden;
                text-overflow: ellipsis;
            }}

            .cs-sidebar-brand-subtitle {{
                font-size: 0.7rem;
                font-weight: 500;
                color: {p['muted']};
                text-transform: uppercase;
                letter-spacing: 0.05em;
                white-space: nowrap;
                overflow: hidden;
                text-overflow: ellipsis;
            }}

            /* Sidebar navigation */
            .cs-sidebar-nav {{
                flex: 1;
                padding: 1rem 0.75rem;
                overflow-y: auto;
            }}

            .cs-nav-section {{
                margin-bottom: 1.5rem;
            }}

            .cs-nav-section-label {{
                font-size: 0.65rem;
                font-weight: 600;
                text-transform: uppercase;
                letter-spacing: 0.08em;
                color: {p['muted']};
                padding: 0 1rem;
                margin-bottom: 0.5rem;
            }}

            .cs-nav-item {{
                display: flex;
                align-items: center;
                gap: 0.75rem;
                padding: 0.625rem 1rem;
                border-radius: var(--radius);
                font-size: 0.875rem;
                font-weight: 500;
                color: {p['nav_text']};
                cursor: pointer;
                transition: all var(--transition);
                border: 1px solid transparent;
                margin-bottom: 0.25rem;
                text-decoration: none;
            }}

            .cs-nav-item:hover {{
                background-color: {p['nav_hover_bg']};
                color: {p['text']};
            }}

            .cs-nav-item.active {{
                background-color: {p['nav_active_bg']};
                color: {p['nav_active_text']};
                border-color: {p['accent']};
            }}

            .cs-nav-item.active:hover {{
                background-color: {p['nav_active_bg']};
            }}

            .cs-nav-icon {{
                width: 20px;
                height: 20px;
                display: flex;
                align-items: center;
                justify-content: center;
                flex-shrink: 0;
                font-size: 1rem;
            }}

            .cs-nav-text {{
                flex: 1;
                white-space: nowrap;
                overflow: hidden;
                text-overflow: ellipsis;
            }}

            /* Real sidebar navigation buttons styled as nav items */
            section[data-testid="stSidebar"] .stButton > button {{
                justify-content: flex-start !important;
                text-align: left !important;
                background: transparent !important;
                border: 1px solid transparent !important;
                color: {p['nav_text']} !important;
                box-shadow: none !important;
                font-weight: 500 !important;
                font-size: 0.875rem !important;
                padding: 0.625rem 1rem !important;
                margin-bottom: 0.25rem;
                transform: none !important;
            }}

            section[data-testid="stSidebar"] .stButton > button:hover {{
                background-color: {p['nav_hover_bg']} !important;
                color: {p['text']} !important;
                border-color: transparent !important;
            }}

            section[data-testid="stSidebar"] .stButton > button[kind="primary"] {{
                background: {p['nav_active_bg']} !important;
                color: {p['nav_active_text']} !important;
                border-color: {p['accent']} !important;
            }}

            section[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {{
                background: {p['nav_active_bg']} !important;
                color: {p['nav_active_text']} !important;
            }}

            /* Sidebar footer - model status */
            .cs-sidebar-footer {{
                border-top: 1px solid {p['sidebar_border']};
                padding: 1rem 1.5rem;
                background: {p['surface']};
            }}

            .cs-sidebar-footer-section {{
                margin-bottom: 1rem;
            }}

            .cs-sidebar-footer-label {{
                font-size: 0.65rem;
                font-weight: 600;
                text-transform: uppercase;
                letter-spacing: 0.08em;
                color: {p['muted']};
                margin-bottom: 0.5rem;
            }}

            .cs-model-status {{
                display: flex;
                align-items: center;
                gap: 0.5rem;
                padding: 0.5rem 0.75rem;
                background: {p['surface_alt']};
                border: 1px solid {p['border']};
                border-radius: var(--radius);
                font-size: 0.75rem;
            }}

            .cs-model-status-indicator {{
                width: 8px;
                height: 8px;
                border-radius: 50%;
                flex-shrink: 0;
            }}

            .cs-model-status-indicator.ready {{ background: {p['success']}; }}
            .cs-model-status-indicator.pending {{ background: {p['warning']}; }}

            .cs-model-status-text {{
                color: {p['text_secondary']};
                white-space: nowrap;
                overflow: hidden;
                text-overflow: ellipsis;
            }}

            .cs-active-image {{
                font-size: 0.7rem;
                color: {p['muted']};
                padding: 0.25rem 0;
            }}

            .cs-active-image-name {{
                color: {p['text']};
                font-weight: 500;
                max-width: 100%;
                overflow: hidden;
                text-overflow: ellipsis;
                white-space: nowrap;
                display: block;
            }}

            /* ===== TOP HEADER ===== */
            .cs-header {{
                position: fixed;
                top: 0;
                left: var(--sidebar-width);
                right: 0;
                height: var(--header-height);
                background: {p['header_bg']};
                border-bottom: 1px solid {p['header_border']};
                display: grid;
                grid-template-columns: 1fr auto 1fr;
                align-items: center;
                padding: 0 2rem;
                z-index: 50;
                box-shadow: {p['shadow_card']};
            }}

            .cs-header-left {{
                display: flex;
                align-items: center;
                gap: 1.5rem;
            }}

            .cs-header-title {{
                font-size: 1.25rem;
                font-weight: 700;
                color: {p['text']};
                letter-spacing: -0.01em;
            }}

            .cs-header-divider {{
                width: 1px;
                height: 24px;
                background: {p['border']};
            }}

            .cs-header-breadcrumb {{
                font-size: 0.8rem;
                color: {p['text_secondary']};
            }}

            .cs-header-breadcrumb-current {{
                color: {p['text']};
                font-weight: 500;
            }}

            .cs-header-right {{
                display: flex;
                align-items: center;
                justify-content: flex-end;
                gap: 1rem;
            }}

            .cs-header-emblem {{
                height: 44px;
                width: auto;
                max-width: 64px;
                object-fit: contain;
                display: block;
                flex-shrink: 0;
            }}

            .cs-college-brand {{
                justify-self: center;
                text-align: center;
                min-width: 0;
            }}

            .cs-college-name {{
                font-size: 1rem;
                font-weight: 600;
                color: {p['text']};
                letter-spacing: 0.02em;
                line-height: 1.25;
                white-space: nowrap;
            }}

            .cs-college-subtitle {{
                font-size: 0.68rem;
                font-weight: 500;
                color: {p['muted']};
                letter-spacing: 0.05em;
                line-height: 1.3;
                white-space: nowrap;
            }}

            .cs-theme-toggle {{
                display: flex;
                align-items: center;
                gap: 0.5rem;
                padding: 0.375rem 0.75rem;
                background: {p['surface']};
                border: 1px solid {p['border']};
                border-radius: var(--radius);
                font-size: 0.75rem;
                font-weight: 500;
                color: {p['text']};
                cursor: pointer;
                transition: all var(--transition);
            }}

            .cs-theme-toggle:hover {{
                border-color: {p['border_strong']};
                background: {p['surface_alt']};
            }}

            /* ===== MAIN CONTENT ===== */
            .cs-main {{
                margin-left: var(--sidebar-width);
                margin-top: var(--header-height);
                min-height: calc(100vh - var(--header-height));
                padding: var(--content-padding);
                background: {p['bg']};
            }}

            .cs-content {{
                max-width: var(--content-max-width);
                margin: 0 auto;
                width: 100%;
            }}

            /* Offset Streamlit's own main container for sidebar + fixed header.
               Markdown wrapper divs cannot contain later Streamlit elements,
               so the offset must target the main block container itself. */
            [data-testid="stMainBlockContainer"] {{
                margin-left: calc(var(--sidebar-width) + max(0px, (100vw - var(--sidebar-width) - var(--content-max-width)) / 2));
                margin-top: var(--header-height);
                max-width: var(--content-max-width);
                padding-top: var(--content-padding);
                padding-bottom: var(--content-padding);
            }}

            /* ===== PAGE HEADER (within content) ===== */
            .cs-page-header {{
                margin-bottom: 2rem;
            }}

            .cs-page-title {{
                font-size: 1.75rem;
                font-weight: 800;
                letter-spacing: -0.02em;
                color: {p['text']};
                margin: 0 0 0.5rem 0;
            }}

            .cs-page-description {{
                font-size: 0.95rem;
                font-weight: 400;
                color: {p['text_secondary']};
                margin: 0;
                max-width: 700px;
                line-height: 1.6;
            }}

            /* ===== GRID SYSTEM ===== */
            .cs-grid {{
                display: grid;
                gap: 1.5rem;
            }}

            .cs-grid-2 {{ grid-template-columns: repeat(2, 1fr); }}
            .cs-grid-3 {{ grid-template-columns: repeat(3, 1fr); }}
            .cs-grid-4 {{ grid-template-columns: repeat(4, 1fr); }}
            .cs-grid-5 {{ grid-template-columns: repeat(5, 1fr); }}

            @media (max-width: 1200px) {{
                .cs-grid-4, .cs-grid-5 {{ grid-template-columns: repeat(2, 1fr); }}
                .cs-grid-3 {{ grid-template-columns: repeat(2, 1fr); }}
            }}

            @media (max-width: 768px) {{
                .cs-grid-2, .cs-grid-3, .cs-grid-4, .cs-grid-5 {{ grid-template-columns: 1fr; }}
            }}

            /* ===== CARDS ===== */
            .cs-card {{
                background-color: {p['surface']};
                border: 1px solid {p['border']};
                border-radius: var(--radius);
                padding: 1.5rem;
                box-shadow: {p['shadow_card']};
                transition: box-shadow var(--transition), border-color var(--transition);
            }}

            .cs-card:hover {{
                box-shadow: {p['shadow_hover']};
                border-color: {p['border_strong']};
            }}

            .cs-card-elevated {{
                background-color: {p['surface_elevated']};
                border: 1px solid {p['border']};
                border-radius: var(--radius);
                padding: 1.5rem;
                box-shadow: {p['shadow']};
            }}

            .cs-card-header {{
                display: flex;
                align-items: flex-start;
                justify-content: space-between;
                gap: 1rem;
                margin-bottom: 1rem;
                padding-bottom: 0.75rem;
                border-bottom: 1px solid {p['border']};
            }}

            .cs-card-title {{
                font-size: 1rem;
                font-weight: 600;
                color: {p['text']};
                margin: 0;
            }}

            .cs-card-subtitle {{
                font-size: 0.8rem;
                color: {p['text_secondary']};
                margin: 0.25rem 0 0 0;
            }}

            .cs-card-badge {{
                flex-shrink: 0;
            }}

            /* ===== METRIC CARDS ===== */
            .cs-metric-card {{
                background-color: {p['surface']};
                border: 1px solid {p['border']};
                border-radius: var(--radius);
                padding: 1.25rem;
                box-shadow: {p['shadow_card']};
                transition: box-shadow var(--transition), border-color var(--transition);
            }}

            .cs-metric-card:hover {{
                box-shadow: {p['shadow_hover']};
                border-color: {p['border_strong']};
            }}

            .cs-metric-label {{
                font-size: 0.7rem;
                font-weight: 600;
                text-transform: uppercase;
                letter-spacing: 0.08em;
                color: {p['muted']};
                margin-bottom: 0.5rem;
            }}

            .cs-metric-value {{
                font-size: 2rem;
                font-weight: 700;
                color: {p['text']};
                line-height: 1.2;
                margin: 0;
            }}

            .cs-metric-delta {{
                font-size: 0.75rem;
                font-weight: 500;
                margin-top: 0.5rem;
            }}

            .cs-metric-delta.positive {{ color: {p['success']}; }}
            .cs-metric-delta.negative {{ color: {p['danger']}; }}
            .cs-metric-delta.neutral {{ color: {p['muted']}; }}

            /* ===== BADGES ===== */
            .cs-badge {{
                display: inline-flex;
                align-items: center;
                padding: 0.2rem 0.65rem;
                border-radius: 999px;
                font-size: 0.7rem;
                font-weight: 600;
                letter-spacing: 0.03em;
                border: 1px solid transparent;
            }}

            .cs-badge-ok {{ background: {p['success_bg']}; color: {p['success']}; border-color: {p['success_border']}; }}
            .cs-badge-warn {{ background: {p['warning_bg']}; color: {p['warning']}; border-color: {p['warning_border']}; }}
            .cs-badge-danger {{ background: {p['danger_bg']}; color: {p['danger']}; border-color: {p['danger_border']}; }}
            .cs-badge-info {{ background: {p['info_bg']}; color: {p['info']}; border-color: {p['info_border']}; }}
            .cs-badge-neutral {{ background: {p['accent_soft']}; color: {p['accent']}; border-color: {p['accent']}; }}

            /* ===== SECTION HEADERS ===== */
            .cs-section-header {{
                font-size: 1.125rem;
                font-weight: 700;
                color: {p['text']};
                margin: 2rem 0 1rem 0;
                display: flex;
                align-items: center;
                gap: 0.75rem;
            }}

            .cs-section-header::before {{
                content: "";
                width: 4px;
                height: 1.125rem;
                background: linear-gradient(180deg, {p['accent']}, {p['blue']});
                border-radius: 2px;
            }}

            .cs-section-header:first-child {{
                margin-top: 0;
            }}

            .cs-subsection-header {{
                font-size: 0.95rem;
                font-weight: 600;
                color: {p['text']};
                margin: 1.5rem 0 0.75rem 0;
            }}

            .cs-divider {{
                border-top: 1px solid {p['border']};
                margin: 1.5rem 0;
            }}

            /* ===== BUTTONS ===== */
            .stButton > button {{
                border-radius: var(--radius) !important;
                font-weight: 600 !important;
                font-size: 0.875rem !important;
                padding: 0.625rem 1.25rem !important;
                transition: all var(--transition) !important;
                border: 1px solid transparent !important;
                white-space: nowrap;
            }}

            .stButton > button[kind="primary"] {{
                background: linear-gradient(135deg, {p['accent']}, {p['accent_hover']}) !important;
                color: white !important;
                box-shadow: 0 2px 8px {p['accent_glow']} !important;
            }}

            .stButton > button[kind="primary"]:hover {{
                transform: translateY(-1px);
                box-shadow: 0 4px 16px {p['accent_glow']} !important;
            }}

            .stButton > button[kind="secondary"] {{
                background-color: {p['surface']} !important;
                color: {p['text']} !important;
                border-color: {p['border']} !important;
            }}

            .stButton > button[kind="secondary"]:hover {{
                background-color: {p['surface_alt']} !important;
                border-color: {p['border_strong']} !important;
            }}

            /* Full width button utility */
            .cs-btn-full .stButton > button {{ width: 100% !important; }}

            /* ===== FORM INPUTS ===== */
            .stTextInput > div > div > input,
            .stNumberInput > div > div > input {{
                background-color: {p['input_bg']} !important;
                border: 1px solid {p['input_border']} !important;
                border-radius: var(--radius) !important;
                color: {p['text']} !important;
                transition: border-color var(--transition), box-shadow var(--transition) !important;
            }}

            .stTextInput > div > div > input:focus,
            .stNumberInput > div > div > input:focus {{
                border-color: {p['input_focus']} !important;
                box-shadow: 0 0 0 3px {p['accent_soft']} !important;
            }}

            /* Selectbox normalization, scoped to stSelectbox only.
               Streamlit 1.65 renders selectbox as a React-Aria combobox:
               a bordered wrapper div (direct parent of the <input>) whose
               focus-within border uses Streamlit's default primary red,
               while the global :focus-visible outline below draws a teal
               box around the inner input and the editable input shows a
               text caret. The old ".stSelectbox > div > div > div" chain
               does not reliably target this wrapper in 1.65's DOM. */
            [data-testid="stSelectbox"] div:has(> input) {{
                background-color: {p['input_bg']} !important;
                border: 1px solid {p['input_border']} !important;
                border-radius: var(--radius) !important;
                box-shadow: none !important;
                transition: border-color var(--transition), box-shadow var(--transition) !important;
            }}

            [data-testid="stSelectbox"]:focus-within div:has(> input),
            [data-testid="stSelectbox"] div:has(> input)[data-focus-within] {{
                border-color: {p['input_focus']} !important;
                box-shadow: 0 0 0 3px {p['accent_soft']} !important;
            }}

            [data-testid="stSelectbox"] input {{
                caret-color: transparent !important;
                cursor: pointer !important;
                outline: none !important;
                box-shadow: none !important;
            }}

            [data-testid="stSelectbox"] input:focus-visible {{
                outline: none !important;
            }}

            .stTextArea > div > div > textarea {{
                background-color: {p['input_bg']} !important;
                border: 1px solid {p['input_border']} !important;
                border-radius: var(--radius) !important;
                color: {p['text']} !important;
            }}

            .stTextArea > div > div > textarea:focus {{
                border-color: {p['input_focus']} !important;
                box-shadow: 0 0 0 3px {p['accent_soft']} !important;
            }}

            /* ===== FILE UPLOADER ===== */
            .cs-upload-area {{
                background-color: {p['surface']};
                border: 2px dashed {p['border']};
                border-radius: var(--radius-lg);
                padding: 3rem 2rem;
                text-align: center;
                transition: all var(--transition);
                cursor: pointer;
            }}

            .cs-upload-area:hover,
            .cs-upload-area.drag-active {{
                border-color: {p['accent']};
                background-color: {p['accent_soft']};
            }}

            .cs-upload-icon {{
                width: 48px;
                height: 48px;
                margin: 0 auto 1rem;
                color: {p['muted']};
            }}

            .cs-upload-text {{
                font-size: 1rem;
                font-weight: 500;
                color: {p['text']};
                margin-bottom: 0.5rem;
            }}

            .cs-upload-hint {{
                font-size: 0.8rem;
                color: {p['muted']};
            }}

            .stFileUploader > div > div {{
                background-color: transparent !important;
                border: none !important;
                padding: 0 !important;
            }}

            .stFileUploader > div > div > div {{
                color: transparent !important;
            }}

            /* Hide the default file uploader text */
            .stFileUploader label {{
                display: none !important;
            }}

            /* ===== TABS ===== */
            .stTabs [data-baseweb="tab-list"] {{
                gap: 4px;
                background-color: {p['surface']};
                border-radius: var(--radius);
                padding: 4px;
                border: 1px solid {p['border']};
                margin-bottom: 1.5rem;
            }}

            .stTabs [data-baseweb="tab"] {{
                background-color: transparent !important;
                color: {p['text_secondary']} !important;
                border-radius: calc(var(--radius) - 2px) !important;
                font-weight: 500 !important;
                font-size: 0.875rem !important;
                padding: 0.625rem 1.25rem !important;
                transition: all var(--transition) !important;
            }}

            .stTabs [aria-selected="true"] {{
                background-color: {p['surface_elevated']} !important;
                color: {p['accent']} !important;
                box-shadow: {p['shadow_card']} !important;
            }}

            /* ===== EXPANDER ===== */
            .streamlit-expanderHeader {{
                background-color: {p['surface']} !important;
                border: 1px solid {p['border']} !important;
                border-radius: var(--radius) !important;
                font-weight: 600 !important;
                color: {p['text']} !important;
                padding: 0.75rem 1rem !important;
            }}

            .streamlit-expanderContent {{
                background-color: {p['surface']} !important;
                border: 1px solid {p['border']} !important;
                border-top: none !important;
                border-radius: 0 0 var(--radius) var(--radius) !important;
                padding: 1rem !important;
            }}

            /* ===== DATAFRAME / TABLES ===== */
            .stDataFrame {{
                border: 1px solid {p['border']} !important;
                border-radius: var(--radius) !important;
                overflow: hidden !important;
            }}

            .stDataFrame th {{
                background-color: {p['table_header']} !important;
                color: {p['text']} !important;
                font-weight: 600 !important;
                font-size: 0.75rem !important;
                text-transform: uppercase;
                letter-spacing: 0.05em;
                border-bottom: 2px solid {p['border']} !important;
                padding: 0.75rem 1rem !important;
            }}

            .stDataFrame td {{
                background-color: {p['surface']} !important;
                color: {p['text']} !important;
                font-size: 0.85rem !important;
                padding: 0.625rem 1rem !important;
                border-bottom: 1px solid {p['border']} !important;
            }}

            .stDataFrame tr:nth-child(even) td {{
                background-color: {p['table_row_alt']} !important;
            }}

            /* ===== METRICS (Streamlit native) ===== */
            div[data-testid="stMetric"] {{
                background-color: {p['surface']};
                border: 1px solid {p['border']};
                border-radius: var(--radius);
                padding: 1rem 1.25rem;
                box-shadow: {p['shadow_card']};
                transition: box-shadow var(--transition), border-color var(--transition);
            }}

            div[data-testid="stMetric"]:hover {{
                box-shadow: {p['shadow_hover']};
                border-color: {p['border_strong']};
            }}

            div[data-testid="stMetricLabel"] {{
                font-size: 0.7rem !important;
                font-weight: 600 !important;
                color: {p['muted']} !important;
                text-transform: uppercase;
                letter-spacing: 0.08em;
            }}

            div[data-testid="stMetricValue"] {{
                font-size: 1.75rem !important;
                font-weight: 700 !important;
                color: {p['text']} !important;
                line-height: 1.2 !important;
            }}

            /* ===== ALERTS ===== */
            .stAlert {{
                border-radius: var(--radius) !important;
                border: 1px solid !important;
                padding: 1rem 1.25rem !important;
            }}

            .stAlert[data-testid="stAlert-success"] {{
                background-color: {p['success_bg']} !important;
                border-color: {p['success_border']} !important;
                color: {p['success']} !important;
            }}

            .stAlert[data-testid="stAlert-warning"] {{
                background-color: {p['warning_bg']} !important;
                border-color: {p['warning_border']} !important;
                color: {p['warning']} !important;
            }}

            .stAlert[data-testid="stAlert-error"] {{
                background-color: {p['danger_bg']} !important;
                border-color: {p['danger_border']} !important;
                color: {p['danger']} !important;
            }}

            .stAlert[data-testid="stAlert-info"] {{
                background-color: {p['info_bg']} !important;
                border-color: {p['info_border']} !important;
                color: {p['info']} !important;
            }}

            /* ===== PROGRESS BAR ===== */
            .stProgress > div > div > div {{
                background: linear-gradient(90deg, {p['accent']}, {p['blue']}) !important;
                border-radius: 999px !important;
            }}

            .stProgress > div > div {{
                background-color: {p['surface_alt']} !important;
                border-radius: 999px !important;
            }}

            /* ===== SLIDER ===== */
            .stSlider > div > div > div[role="slider"] {{
                background: {p['accent']} !important;
            }}

            .stSlider > div > div > div[data-testid="stTickBar"] {{
                background: {p['border']} !important;
            }}

            /* ===== IMAGE ===== */
            .stImage > div > div > figcaption {{
                color: {p['muted']} !important;
                font-size: 0.8rem !important;
                font-weight: 500 !important;
                margin-top: 0.5rem !important;
            }}

            /* ===== MARKDOWN ===== */
            .stMarkdown code {{
                background-color: {p['code_bg']};
                color: {p['accent']};
                padding: 0.15rem 0.4rem;
                border-radius: var(--radius-sm);
                font-size: 0.85em;
                font-family: 'JetBrains Mono', 'Fira Code', monospace;
            }}

            .stMarkdown pre {{
                background-color: {p['code_bg']};
                border: 1px solid {p['border']};
                border-radius: var(--radius);
                padding: 1rem;
                overflow-x: auto;
            }}

            .stMarkdown pre code {{
                background-color: transparent;
                padding: 0;
                color: {p['text']};
            }}

            /* ===== SCROLLBAR ===== */
            ::-webkit-scrollbar {{
                width: 8px;
                height: 8px;
            }}

            ::-webkit-scrollbar-track {{
                background: {p['bg']};
            }}

            ::-webkit-scrollbar-thumb {{
                background: {p['border']};
                border-radius: 4px;
            }}

            ::-webkit-scrollbar-thumb:hover {{
                background: {p['border_strong']};
            }}

            /* ===== RESPONSIVE ===== */
            @media (max-width: 1024px) {{
                .cs-page-title {{ font-size: 1.5rem; }}
                .cs-card {{ padding: 1.25rem; }}
                .cs-metric-value {{ font-size: 1.75rem; }}
                .cs-header {{ padding: 0 1.5rem; }}
                .cs-college-name {{ font-size: 0.88rem; }}
                .cs-college-subtitle {{ display: none; }}
            }}

            @media (max-width: 768px) {{
                :root {{
                    --sidebar-width: 0;
                    --content-padding: 1.5rem;
                }}
                .cs-main {{
                    margin-left: 0;
                }}
                [data-testid="stMainBlockContainer"] {{
                    margin-left: 0;
                    max-width: 100%;
                }}
                .cs-header {{
                    left: 0;
                }}
                .cs-college-brand {{
                    display: none;
                }}
                .cs-header-emblem {{
                    height: 36px;
                }}
                .stTabs [data-baseweb="tab"] {{ padding: 0.5rem 0.85rem !important; font-size: 0.82rem !important; }}
            }}

            /* ===== ACCESSIBILITY ===== */
            *:focus-visible {{
                outline: 2px solid {p['accent']} !important;
                outline-offset: 2px !important;
            }}

            @media (prefers-reduced-motion: reduce) {{
                *, *::before, *::after {{
                    animation-duration: 0.01ms !important;
                    animation-iteration-count: 1 !important;
                    transition-duration: 0.01ms !important;
                }}
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )
    return p


def render_sidebar(palette: dict, nav_sections: list, current_section: str, unet_status: dict, checkpoint_inventory: list, active_image_meta: dict | None, on_navigate) -> None:
    """Render the complete sidebar with brand, navigation, and model status.

    Navigation uses real Streamlit sidebar buttons (styled as nav items via
    CSS) so clicks use the supported widget event path instead of injected
    JavaScript, which Streamlit's markdown sanitizer strips.
    """

    # Model status
    if unet_status["available"]:
        model_indicator = "ready"
        model_text = f"{unet_status['model_role']}: {unet_status['model_version']} ({unet_status['size_mb']} MB)"
    else:
        model_indicator = "pending"
        model_text = "CrackUNet-v2-384 candidate checkpoint missing"

    # Classifier status
    cls_lines = ""
    for row in checkpoint_inventory:
        if row["available_locally"]:
            cls_lines += f'<div class="cs-model-status"><span class="cs-model-status-indicator ready"></span><span class="cs-model-status-text">{row["model_name"]} ({row["size_mb"]} MB)</span></div>'
        elif row["release_configured"]:
            cls_lines += f'<div class="cs-model-status"><span class="cs-model-status-indicator ready" style="background: {palette["blue"]};"></span><span class="cs-model-status-text">{row["model_name"]} (Release ready)</span></div>'
        else:
            cls_lines += f'<div class="cs-model-status"><span class="cs-model-status-indicator pending"></span><span class="cs-model-status-text">{row["model_name"]} (No local weights)</span></div>'

    # Active image
    active_image_html = ""
    if active_image_meta:
        active_image_html = f'''
            <div class="cs-active-image">
                <span>File: </span><span class="cs-active-image-name">{active_image_meta.get('filename', '')}</span>
            </div>
            <div class="cs-active-image">
                <span>Modality: </span><span class="cs-active-image-name">{active_image_meta.get('modality', '')}</span>
            </div>
        '''

    st.sidebar.markdown(
        f"""
        <div class="cs-sidebar-brand">
            <div class="cs-sidebar-brand-icon">CS</div>
            <div class="cs-sidebar-brand-text">
                <span class="cs-sidebar-brand-title">Crack Sense</span>
                <span class="cs-sidebar-brand-subtitle">Concrete Inspection AI</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.sidebar.markdown('<div class="cs-nav-section-label" style="padding: 1rem 1rem 0.25rem;">Inspection</div>', unsafe_allow_html=True)
    for section in nav_sections:
        is_active = section == current_section
        icon = _get_nav_icon(section)
        if st.sidebar.button(
            f"{icon}  {section}",
            key=f"cs_nav_{section}",
            type="primary" if is_active else "secondary",
            use_container_width=True,
        ):
            if not is_active:
                on_navigate(section)

    # NOTE: assemble with "\n".join and no blank lines. A blank line (e.g. an
    # empty interpolation on its own line) terminates the Markdown HTML block,
    # and the remaining indented lines then render as a literal code block.
    active_section_html = (
        f'<div class="cs-sidebar-footer-section"><div class="cs-sidebar-footer-label">Active Image</div>{active_image_html}</div>'
        if active_image_meta else ""
    )
    footer_lines = [
        '<div class="cs-sidebar-footer">',
        '<div class="cs-sidebar-footer-section">',
        '<div class="cs-sidebar-footer-label">Primary Segmentation Model</div>',
        '<div class="cs-model-status">',
        f'<span class="cs-model-status-indicator {model_indicator}"></span>',
        f'<span class="cs-model-status-text">{model_text}</span>',
        "</div>",
        "</div>",
        '<div class="cs-sidebar-footer-section">',
        '<div class="cs-sidebar-footer-label">Benchmark Classifiers</div>',
    ]
    if cls_lines:
        footer_lines.append(cls_lines)
    footer_lines.append("</div>")
    if active_section_html:
        footer_lines.append(active_section_html)
    footer_lines += [
        '<div class="cs-sidebar-footer-section">',
        '<div class="cs-sidebar-footer-label">Interface Theme</div>',
        "</div>",
        "</div>",
    ]
    st.sidebar.markdown("\n".join(footer_lines), unsafe_allow_html=True)
    st.sidebar.radio(
        "Interface Theme",
        ["Dark", "Light"],
        horizontal=True,
        key="ui_theme_mode",
        label_visibility="collapsed",
    )


def render_header(palette: dict, current_section: str, theme_mode: str) -> None:
    """Render the top header: emblem + section title (left), college name (centred), theme indicator (right)."""
    breadcrumb = _get_breadcrumb(current_section)
    emblem_uri = _college_emblem_data_uri()
    theme_icon = "☀️" if theme_mode == "Light" else "🌙"
    theme_label = "Light" if theme_mode == "Light" else "Dark"

    # Assemble line-by-line with no blank lines: a blank line (e.g. an empty
    # emblem interpolation on its own line) terminates the Markdown HTML
    # block, and the remaining indented lines render as a literal code block.
    lines = [
        '<div class="cs-header">',
        '<div class="cs-header-left">',
    ]
    if emblem_uri:
        lines.append(
            f'<img class="cs-header-emblem" src="{emblem_uri}" alt="Sai Vidya Institute of Technology emblem" />'
        )
    lines += [
        f'<span class="cs-header-title">{current_section}</span>',
        '<span class="cs-header-divider"></span>',
        f'<span class="cs-header-breadcrumb">{breadcrumb}</span>',
        "</div>",
        '<div class="cs-college-brand">',
        '<div class="cs-college-name">Sai Vidya Institute of Technology</div>',
        '<div class="cs-college-subtitle">An Autonomous Institute under VTU</div>',
        "</div>",
        '<div class="cs-header-right">',
        f'<div class="cs-theme-toggle" style="cursor: default;"><span>{theme_icon}</span><span>{theme_label} mode</span></div>',
        "</div>",
        "</div>",
    ]
    st.markdown("\n".join(lines), unsafe_allow_html=True)


def render_page_header(palette: dict, title: str, description: str) -> None:
    """Render the page header within the content area."""
    st.markdown(
        f"""
        <div class="cs-page-header">
            <h1 class="cs-page-title">{title}</h1>
            <p class="cs-page-description">{description}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _get_nav_icon(section: str) -> str:
    icons = {
        "Dashboard": "📊",
        "Image Upload and Inspection": "📤",
        "Crack Segmentation": "🔍",
        "Crack Measurements": "📏",
        "Crack Monitoring": "📈",
        "Preventive Maintenance": "🛡️",
        "NDT Testing": "📡",
        "Model Performance": "📋",
        "Inspection History": "📚",
        "Reports": "📄",
    }
    return icons.get(section, "📄")


def _get_breadcrumb(section: str) -> str:
    groups = {
        "Dashboard": "Overview",
        "Image Upload and Inspection": "Inspection → Upload",
        "Crack Segmentation": "Inspection → Segmentation",
        "Crack Measurements": "Inspection → Measurements",
        "Crack Monitoring": "Inspection → Monitoring",
        "Preventive Maintenance": "Inspection → Maintenance",
        "NDT Testing": "Inspection → NDT",
        "Model Performance": "Models → Benchmark",
        "Inspection History": "Records → History",
        "Reports": "Records → Reports",
    }
    return groups.get(section, "Overview")