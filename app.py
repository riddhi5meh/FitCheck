"""FitCheck — Streamlit app for evidence-verified resume-to-JD matching."""

from __future__ import annotations

import hashlib
import json

import streamlit as st

from fitcheck.gemini_client import (
    DEFAULT_MODEL,
    GeminiAnalysisError,
    GeminiConfigError,
    analyze_with_gemini,
    load_env_config,
)
from fitcheck.pdf_parser import PDFExtractionError, ParsedResume, extract_text_from_pdf
from fitcheck.schemas import (
    Importance,
    QuoteMatchType,
    RequirementStatus,
    ScoredReport,
    VerifiedRequirement,
    WeightingMode,
)
from fitcheck.scorer import calculate_score

st.set_page_config(
    page_title="FitCheck — Resume & Job Match Analyzer",
    page_icon="🎯",
    layout="wide",
)

# Subtle visual polish for badges and quote blocks.
st.markdown(
    """
    <style>
    .fit-badge {
        display: inline-block;
        padding: 0.18rem 0.6rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-right: 0.35rem;
    }
    .badge-met { background-color: #d1fae5; color: #065f46; }
    .badge-partial { background-color: #fef3c7; color: #92400e; }
    .badge-missing { background-color: #fee2e2; color: #991b1b; }
    .badge-required { background-color: #dbeafe; color: #1e40af; }
    .badge-preferred { background-color: #f3e8ff; color: #6b21a8; }
    .badge-verified { background-color: #dcfce7; color: #166534; }
    .badge-normalized { background-color: #e0f2fe; color: #075985; }
    .badge-unverified { background-color: #fecaca; color: #7f1d1d; }
    .badge-neutral { background-color: #f3f4f6; color: #374151; }
    .quote-box {
        border-left: 4px solid #3b82f6;
        background-color: #f8fafc;
        color: #1e293b;
        padding: 0.6rem 0.9rem;
        border-radius: 0 0.4rem 0.4rem 0;
        font-style: italic;
        margin: 0.4rem 0 0.6rem 0;
    }
    .quote-box-bad {
        border-left: 4px solid #dc2626;
        background-color: #fef2f2;
        color: #7f1d1d;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _fit_band(score: float) -> tuple[str, str]:
    if score >= 80:
        return "Strong Fit", "green"
    if score >= 60:
        return "Good Fit", "blue"
    if score >= 40:
        return "Partial Fit", "orange"
    return "Low Fit", "red"


def _status_badge_html(status: RequirementStatus) -> str:
    label = status.value.upper()
    css = f"badge-{status.value}"
    return f'<span class="fit-badge {css}">{label}</span>'


def _importance_badge_html(importance: Importance) -> str:
    label = importance.value.title()
    css = f"badge-{importance.value}"
    return f'<span class="fit-badge {css}">{label}</span>'


def _verification_badge_html(item: VerifiedRequirement) -> str:
    mt = item.verification.match_type
    if mt == QuoteMatchType.EXACT:
        return '<span class="fit-badge badge-verified">✓ Exact Quote Match</span>'
    if mt == QuoteMatchType.NORMALIZED_EXACT:
        return '<span class="fit-badge badge-normalized">✓ Normalized Match</span>'
    if mt == QuoteMatchType.NOT_FOUND:
        return '<span class="fit-badge badge-unverified">✗ Quote Not Found</span>'
    if item.claimed_status == RequirementStatus.MISSING:
        return '<span class="fit-badge badge-neutral">No Quote Expected</span>'
    return '<span class="fit-badge badge-unverified">✗ Missing Quote</span>'


def _render_requirement_card(item: VerifiedRequirement, index: int) -> None:
    status_emoji = {
        RequirementStatus.MET: "✅",
        RequirementStatus.PARTIAL: "🟡",
        RequirementStatus.MISSING: "❌",
    }[item.verified_status]

    downgrade_tag = " [DOWNGRADED]" if item.downgraded else ""
    header = (
        f"{status_emoji} **{index}. {item.requirement}** "
        f"— *{item.category}* ({item.importance.value}){downgrade_tag}"
    )

    with st.expander(header, expanded=item.downgraded):
        badges = (
            _status_badge_html(item.verified_status)
            + _importance_badge_html(item.importance)
            + _verification_badge_html(item)
        )
        st.markdown(badges, unsafe_allow_html=True)

        if item.downgraded:
            st.warning(
                f"Gemini marked this **{item.claimed_status.value}**, "
                "but strict verification downgraded it to **missing** (0 credit) "
                "because the evidence quote could not be verified in the resume."
            )
        elif (
            item.claimed_status != RequirementStatus.MISSING
            and not item.verification.verified
        ):
            st.warning(
                "Evidence quote could not be verified in the resume. "
                "Enable **Strict quote verification** in the sidebar to downgrade unverified claims."
            )

        if item.evidence_quote:
            box_class = "quote-box" if item.verification.verified else "quote-box quote-box-bad"
            st.markdown(
                f'<div class="{box_class}">“{item.evidence_quote}”</div>',
                unsafe_allow_html=True,
            )
            st.caption(f"Verification: {item.verification.note}")
        elif item.verified_status == RequirementStatus.MISSING and not item.downgraded:
            st.caption("No supporting evidence found in the resume.")

        st.markdown(f"**Reasoning:** {item.reasoning}")
        st.caption(
            f"Scoring contribution: credit `{item.credit:.1f}` × weight `{item.weight:.1f}` "
            f"= `{item.credit * item.weight:.1f}` points"
        )


def _render_report(report: ScoredReport) -> None:
    scores = report.scores
    band_label, _ = _fit_band(scores.overall_score)

    st.divider()
    title_suffix = f" — {report.role_title}" if report.role_title else ""
    st.subheader(f"FitCheck Results{title_suffix}")
    st.write(report.summary)

    # KPI Row
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Overall Fit Score", f"{scores.overall_score:.1f}%", band_label)
    with c2:
        req_text = f"{scores.required_score:.1f}%" if scores.required_score is not None else "N/A"
        st.metric("Required Score", req_text)
    with c3:
        pref_text = f"{scores.preferred_score:.1f}%" if scores.preferred_score is not None else "N/A"
        st.metric("Preferred Score", pref_text)
    with c4:
        st.metric(
            "Quote Verification",
            f"{scores.quote_verification_rate:.1f}%",
            f"{scores.verified_quote_count}/{scores.claimed_non_missing_count} verified",
        )

    st.progress(min(max(scores.overall_score / 100.0, 0.0), 1.0))

    # Breakdown row
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("✅ Met", scores.met_count)
    m2.metric("🟡 Partial", scores.partial_count)
    m3.metric("❌ Missing", scores.missing_count)
    m4.metric("⚠️ Unverified Quotes", scores.unverified_quote_count)

    st.caption(
        f"Calculated in Python ({report.weighting_mode.value} weighting, "
        f"strict_verification={report.strict_verification}): "
        f"`{scores.earned_weight:.1f} / {scores.total_weight:.1f}` weighted points "
        f"across `{scores.total_requirements}` requirements using `{report.model_name}`."
    )

    if scores.unverified_quote_count > 0:
        action = (
            f"{scores.downgraded_count} claim(s) were downgraded to missing."
            if report.strict_verification
            else "Strict verification is off, so claimed statuses were kept."
        )
        st.error(
            f"{scores.unverified_quote_count} evidence quote(s) failed verification against the resume. {action}"
        )

    # Filter & Requirement List
    st.markdown("### Requirement Breakdown")
    filter_option = st.radio(
        "Filter requirements",
        options=["All", "Met", "Partial", "Missing", "Unverified Quotes"],
        horizontal=True,
        label_visibility="collapsed",
    )

    filtered: list[VerifiedRequirement] = []
    for item in report.requirements:
        if filter_option == "All":
            filtered.append(item)
        elif filter_option == "Met" and item.verified_status == RequirementStatus.MET:
            filtered.append(item)
        elif filter_option == "Partial" and item.verified_status == RequirementStatus.PARTIAL:
            filtered.append(item)
        elif filter_option == "Missing" and item.verified_status == RequirementStatus.MISSING:
            filtered.append(item)
        elif (
            filter_option == "Unverified Quotes"
            and item.claimed_status != RequirementStatus.MISSING
            and not item.verification.verified
        ):
            filtered.append(item)

    if not filtered:
        st.info("No requirements match the selected filter.")
    else:
        for idx, item in enumerate(filtered, start=1):
            _render_requirement_card(item, idx)

    # Export JSON
    st.markdown("### Export")
    report_json = json.dumps(report.model_dump(mode="json"), indent=2)
    dl_col, _ = st.columns([1, 3])
    with dl_col:
        st.download_button(
            label="⬇️ Download Verified JSON Report",
            data=report_json,
            file_name="fitcheck_report.json",
            mime="application/json",
            use_container_width=True,
        )
    with st.expander("View Raw Pydantic-Validated JSON"):
        st.code(report_json, language="json")


def main() -> None:
    env_api_key, env_model = load_env_config()

    st.title("🎯 FitCheck")
    st.caption(
        "Upload a resume PDF and paste a job description. Gemini extracts and assesses "
        "requirements as Pydantic-validated JSON with verbatim quotes; Python verifies "
        "every quote against the resume and computes the final score."
    )

    # Sidebar controls
    with st.sidebar:
        st.header("Settings")
        if env_api_key:
            st.success("GEMINI_API_KEY loaded from `.env`")
        else:
            st.error("GEMINI_API_KEY not found. Copy `.env.example` to `.env` and add your key.")

        model_name = st.text_input(
            "Gemini Model",
            value=env_model or DEFAULT_MODEL,
            help="Defaults to GEMINI_MODEL from .env (or gemini-3.5-flash-lite).",
        ).strip() or DEFAULT_MODEL

        st.divider()
        st.subheader("Python Scoring Rules")
        weighting_choice = st.radio(
            "Weighting Mode",
            options=[WeightingMode.WEIGHTED, WeightingMode.EQUAL],
            format_func=lambda m: (
                "Weighted (required 2×, preferred 1×)"
                if m == WeightingMode.WEIGHTED
                else "Equal (all requirements 1×)"
            ),
        )
        strict_verification = st.toggle(
            "Strict quote verification",
            value=True,
            help="Downgrade any 'met' or 'partial' requirement to 'missing' (0 credit) if its quote cannot be verified in the resume.",
        )

        st.divider()
        st.markdown(
            "**How the score is computed**\n"
            "- `met` = **1.0** credit\n"
            "- `partial` = **0.5** credit\n"
            "- `missing` = **0.0** credit\n"
            "- Score = `(Σ weight × credit) / (Σ weight) × 100`"
        )

    # Inputs
    left, right = st.columns(2)
    parsed_resume: ParsedResume | None = None

    with left:
        st.subheader("1. Resume PDF")
        uploaded_file = st.file_uploader(
            "Upload your resume (text-based PDF)",
            type=["pdf"],
            help="Scanned/image-only PDFs do not contain selectable text.",
        )
        if uploaded_file is not None:
            pdf_bytes = uploaded_file.getvalue()
            pdf_hash = hashlib.sha256(pdf_bytes).hexdigest()
            try:
                if st.session_state.get("parsed_pdf_hash") != pdf_hash:
                    st.session_state["parsed_resume"] = extract_text_from_pdf(pdf_bytes)
                    st.session_state["parsed_pdf_hash"] = pdf_hash
                parsed_resume = st.session_state["parsed_resume"]
                st.caption(
                    f"Extracted **{parsed_resume.word_count}** words across "
                    f"**{parsed_resume.page_count}** page(s)."
                )
                with st.expander("Preview extracted resume text"):
                    st.text(parsed_resume.text)
            except PDFExtractionError as exc:
                st.error(str(exc))

    with right:
        st.subheader("2. Job Description")
        job_description = st.text_area(
            "Paste the full job description",
            height=260,
            placeholder="Paste responsibilities, required qualifications, and preferred skills here...",
        )

    analyze_clicked = st.button(
        "🔍 Run FitCheck",
        type="primary",
        use_container_width=True,
        disabled=(parsed_resume is None or not job_description.strip()),
    )

    if analyze_clicked and parsed_resume is not None:
        with st.spinner("Calling Gemini for structured requirement analysis..."):
            try:
                extraction, used_model = analyze_with_gemini(
                    resume_text=parsed_resume.text,
                    job_description=job_description,
                    model_name=model_name,
                )
                st.session_state["extraction"] = extraction
                st.session_state["used_model"] = used_model
                st.session_state["analysis_resume_text"] = parsed_resume.text
            except GeminiConfigError as exc:
                st.error(f"Configuration error: {exc}")
            except (GeminiAnalysisError, ValueError) as exc:
                st.error(f"Analysis failed: {exc}")

    # Re-score in pure Python whenever cached extraction exists so sidebar toggles update instantly!
    if "extraction" in st.session_state and "analysis_resume_text" in st.session_state:
        report = calculate_score(
            extraction=st.session_state["extraction"],
            resume_text=st.session_state["analysis_resume_text"],
            model_name=st.session_state["used_model"],
            weighting_mode=weighting_choice,
            strict_verification=strict_verification,
        )
        _render_report(report)


if __name__ == "__main__":
    main()
