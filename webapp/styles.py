"""
Theme and CSS styling helpers for CrackSense Streamlit dashboard.
Supports default Dark engineering theme and optional Light theme.
"""

import streamlit as st


def get_theme_palette(theme_mode: str) -> dict[str, str]:
    """Return color tokens for Dark or Light mode."""
    if theme_mode == "Light":
        return {
            "bg": "#F8FAFC",
            "surface": "#FFFFFF",
            "surface_alt": "#F1F5F9",
            "border": "#CBD5E1",
            "text": "#0F172A",
            "muted": "#475569",
            "accent": "#1D4ED8",
            "accent_soft": "rgba(29, 78, 216, 0.10)",
            "success": "#15803D",
            "success_bg": "rgba(21, 128, 61, 0.10)",
            "danger": "#B91C1C",
            "danger_bg": "rgba(185, 28, 28, 0.10)",
            "warning": "#B45309",
            "warning_bg": "rgba(180, 83, 9, 0.10)",
            "sidebar_bg": "#EEF2F7",
        }

    return {
        "bg": "#0B1120",
        "surface": "#111827",
        "surface_alt": "#1E293B",
        "border": "#293548",
        "text": "#F1F5F9",
        "muted": "#94A3B8",
        "accent": "#3B82F6",
        "accent_soft": "rgba(59, 130, 246, 0.14)",
        "success": "#22C55E",
        "success_bg": "rgba(34, 197, 94, 0.12)",
        "danger": "#EF4444",
        "danger_bg": "rgba(239, 68, 68, 0.12)",
        "warning": "#F59E0B",
        "warning_bg": "rgba(245, 158, 11, 0.12)",
        "sidebar_bg": "#0F172A",
    }


def apply_theme(theme_mode: str = "Dark") -> dict[str, str]:
    """Inject responsive engineering dashboard CSS for the chosen theme."""
    p = get_theme_palette(theme_mode)

    st.markdown(
        f"""
        <style>
            .stApp {{
                background-color: {p['bg']};
                color: {p['text']};
            }}
            section[data-testid="stSidebar"] {{
                background-color: {p['sidebar_bg']};
                border-right: 1px solid {p['border']};
            }}
            section[data-testid="stSidebar"] * {{
                color: {p['text']};
            }}
            .cs-hero {{
                background: linear-gradient(135deg, {p['surface']} 0%, {p['surface_alt']} 100%);
                border: 1px solid {p['border']};
                border-radius: 12px;
                padding: 1.4rem 1.6rem;
                margin-bottom: 1.1rem;
            }}
            .cs-title {{
                font-size: 1.95rem;
                font-weight: 800;
                letter-spacing: -0.02em;
                color: {p['text']};
                margin: 0 0 0.25rem 0;
            }}
            .cs-subtitle {{
                font-size: 0.96rem;
                color: {p['muted']};
                margin: 0;
            }}
            .cs-card {{
                background-color: {p['surface']};
                border: 1px solid {p['border']};
                border-radius: 10px;
                padding: 1rem 1.15rem;
                margin-bottom: 0.85rem;
            }}
            .cs-card-label {{
                font-size: 0.78rem;
                text-transform: uppercase;
                letter-spacing: 0.06em;
                color: {p['muted']};
                margin-bottom: 0.25rem;
                font-weight: 600;
            }}
            .cs-card-value {{
                font-size: 1.35rem;
                font-weight: 700;
                color: {p['text']};
                margin: 0;
            }}
            .cs-badge {{
                display: inline-block;
                padding: 0.2rem 0.6rem;
                border-radius: 999px;
                font-size: 0.74rem;
                font-weight: 600;
                letter-spacing: 0.03em;
            }}
            .cs-badge-ok {{
                background: {p['success_bg']};
                color: {p['success']};
                border: 1px solid {p['success']};
            }}
            .cs-badge-warn {{
                background: {p['warning_bg']};
                color: {p['warning']};
                border: 1px solid {p['warning']};
            }}
            .cs-badge-danger {{
                background: {p['danger_bg']};
                color: {p['danger']};
                border: 1px solid {p['danger']};
            }}
            .cs-badge-info {{
                background: {p['accent_soft']};
                color: {p['accent']};
                border: 1px solid {p['accent']};
            }}
            .cs-section-header {{
                font-size: 1.35rem;
                font-weight: 700;
                color: {p['text']};
                margin-bottom: 0.2rem;
            }}
            .cs-divider {{
                border-top: 1px solid {p['border']};
                margin: 1rem 0;
            }}
            .cs-footer {{
                color: {p['muted']};
                font-size: 0.82rem;
                text-align: center;
                padding: 1rem 0 0.5rem 0;
                border-top: 1px solid {p['border']};
                margin-top: 1.5rem;
            }}
            div[data-testid="stMetric"] {{
                background-color: {p['surface']};
                border: 1px solid {p['border']};
                border-radius: 10px;
                padding: 0.75rem 1rem;
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )
    return p
