"""
app.py - Upgraded Streamlit app
Pages:
- Home: load/paste policy, Extract JSON, add to loaded policies list
- Compare Policies: choose multiple loaded policies and compare rule counts and similarity matrix
- Analysis & Metrics: run heuristic + semantic matching across sample profiles, show heatmap and RMSE
"""

import streamlit as st
import json
import os
import io
import base64
import pandas as pd
import matplotlib.pyplot as plt
from policy_extractor import extract_policy, load_text_from_file
from matcher import match_profile_against_policy, semantic_match_profile, combined_match, rmse

st.set_page_config(page_title="Policy → JSON → Matcher (Upgraded)", layout="wide")
st.title("Policy → JSON → Profile Matcher — Upgraded")

# Initialize session state containers
if "policies" not in st.session_state:
    st.session_state["policies"] = []  # list of dicts: {name, text, extracted}
if "policy_text" not in st.session_state:
    st.session_state["policy_text"] = ""
if "selected_policy_index" not in st.session_state:
    st.session_state["selected_policy_index"] = None

# --- Sidebar: samples and navigation ---
st.sidebar.header("Navigation")
page = st.sidebar.radio("Go to", ["Home", "Compare Policies", "Analysis & Metrics"])

st.sidebar.markdown("---")
st.sidebar.header("Samples")
# sample loader buttons - will set policy_text in session_state
if st.sidebar.button("Load sample: Student Discount"):
    st.session_state["policy_text"] = open(os.path.join("samples","sample_policy_student.txt"), "r", encoding="utf-8").read()
if st.sidebar.button("Load sample: Gym Cancellation"):
    st.session_state["policy_text"] = open(os.path.join("samples","sample_policy_gym.txt"), "r", encoding="utf-8").read()
if st.sidebar.button("Load sample: Privacy"):
    st.session_state["policy_text"] = open(os.path.join("samples","sample_policy_privacy.txt"), "r", encoding="utf-8").read()
if st.sidebar.button("Load sample: Leave Policy"):
    st.session_state["policy_text"] = open(os.path.join("samples","sample_policy_leave.txt"), "r", encoding="utf-8").read()

st.sidebar.markdown("---")
st.sidebar.write("Loaded policies:")
for i, p in enumerate(st.session_state["policies"]):
    st.sidebar.write(f"{i}. {p.get('name','policy')} (rules: {len(p.get('extracted',{}).get('rules',[]))})")

# --- Utility: download JSON
def get_download_link_str(data: dict, filename: str = "data.json"):
    b = json.dumps(data, indent=2).encode("utf-8")
    b64 = base64.b64encode(b).decode()
    href = f"data:application/json;base64,{b64}"
    return href

# --- Page: Home ---
if page == "Home":
    st.header("Home — Load / Paste / Extract Policy")
    with st.expander("Instructions (quick)"):
        st.write("""
        1. Paste or upload a policy (txt/pdf).  
        2. Click **Extract & Add** to convert to JSON and add to the loaded policies list.  
        3. Visit Compare Policies and Analysis & Metrics to explore multiple policies and run matching.
        """)

    uploaded = st.file_uploader("Upload policy file (txt or pdf)", type=["txt","pdf"])
    if uploaded is not None:
        # Save uploaded temporarily and load
        temp_path = "uploaded_policy.tmp"
        with open(temp_path, "wb") as f:
            f.write(uploaded.getbuffer())
        try:
            st.session_state["policy_text"] = load_text_from_file(temp_path)
            os.remove(temp_path)
            st.success("File loaded into editor.")
        except Exception as e:
            st.error(f"Could not read file: {e}")
            try:
                st.session_state["policy_text"] = uploaded.getvalue().decode("utf-8", errors="ignore")
            except Exception:
                st.session_state["policy_text"] = ""

    policy_text = st.text_area("Policy text editor", value=st.session_state.get("policy_text",""), height=300, key="policy_text_area")
    st.session_state["policy_text"] = policy_text  # keep in sync

    col1, col2 = st.columns([1,1])
    with col1:
        policy_name = st.text_input("Give a short name for this policy (optional)", value="policy_"+str(len(st.session_state["policies"])+1))
    with col2:
        add_btn = st.button("Extract & Add to loaded policies")

    if add_btn:
        if not policy_text.strip():
            st.warning("Please paste or load some policy text first.")
        else:
            extracted = extract_policy(policy_text)
            item = {"name": policy_name or extracted.get("title","policy"), "text": policy_text, "extracted": extracted}
            st.session_state["policies"].append(item)
            st.success(f"Policy '{item['name']}' added. Rules extracted: {len(extracted.get('rules',[]))}")
            # reset editor to empty for next policy (optional)
            # st.session_state["policy_text"] = ""

    # Show last extracted JSON (if any)
    if st.session_state["policies"]:
        st.markdown("### Latest loaded policy")
        last = st.session_state["policies"][-1]
        st.write(f"**Name:** {last['name']}")
        st.subheader("Extracted JSON")
        st.json(last["extracted"])
        st.markdown("Download:")
        st.markdown(f"[Download JSON]({get_download_link_str(last['extracted'], filename=last['name']+'.json')})")

# --- Page: Compare Policies ---
if page == "Compare Policies":
    st.header("Compare Policies")
    if not st.session_state["policies"]:
        st.info("No policies loaded. Go to Home and add policies or use the sample loaders in the sidebar.")
    else:
        names = [f"{i}: {p.get('name')}" for i,p in enumerate(st.session_state["policies"])]
        selected = st.multiselect("Select policies to compare (choose 2+)", options=names, default=names[:2])
        indices = [int(s.split(":")[0]) for s in selected] if selected else []
        if len(indices) >= 2:
            # Show basic stats
            stats = []
            for idx in indices:
                p = st.session_state["policies"][idx]
                stats.append({
                    "index": idx,
                    "name": p["name"],
                    "rules": len(p["extracted"].get("rules",[])),
                    "entities": sum(len(v) for v in p["extracted"].get("entities",{}).values())
                })
            st.table(pd.DataFrame(stats).set_index("index"))

            # Build similarity matrix over concatenated rules text
            from sklearn.feature_extraction.text import TfidfVectorizer
            texts = []
            for idx in indices:
                p = st.session_state["policies"][idx]
                texts.append("\n".join(p["extracted"].get("rules",[])) or p["text"][:200])
            vec = TfidfVectorizer().fit_transform(texts)
            from sklearn.metrics.pairwise import cosine_similarity
            sim = cosine_similarity(vec)
            sim_df = pd.DataFrame(sim, index=[st.session_state["policies"][i]["name"] for i in indices],
                                  columns=[st.session_state["policies"][i]["name"] for i in indices])
            st.subheader("Rule-text similarity (cosine)")
            st.dataframe(sim_df.style.background_gradient(cmap='Blues'))
            st.write("Heatmap:")
            fig, ax = plt.subplots(figsize=(6,4))
            im = ax.imshow(sim, cmap='Blues')
            ax.set_xticks(range(len(indices))); ax.set_yticks(range(len(indices)))
            ax.set_xticklabels([st.session_state["policies"][i]["name"] for i in indices], rotation=45, ha='right')
            ax.set_yticklabels([st.session_state["policies"][i]["name"] for i in indices])
            fig.colorbar(im, ax=ax)
            st.pyplot(fig)
        else:
            st.info("Select at least two policies to compare.")

# --- Page: Analysis & Metrics ---
if page == "Analysis & Metrics":
    st.header("Analysis & Metrics")
    # select a policy to analyze
    if not st.session_state["policies"]:
        st.info("No policies loaded. Add policies first.")
    else:
        policy_idx = st.selectbox("Choose a policy to analyze", options=list(range(len(st.session_state["policies"]))),
                                  format_func=lambda x: f"{x}: {st.session_state['policies'][x]['name']}")
        policy = st.session_state["policies"][policy_idx]
        st.subheader(f"Policy: {policy['name']}")
        st.write(f"Rules extracted: {len(policy['extracted'].get('rules',[]))}")
        use_semantic = st.checkbox("Enable semantic matching (TF-IDF)", value=True)
        semantic_thresh = st.slider("Semantic match threshold", 0.0, 1.0, 0.15, 0.01)

        # load sample profiles from file
        sample_profiles = []
        try:
            with open("sample_profiles.json","r",encoding="utf-8") as f:
                sample_profiles = json.load(f)
        except Exception:
            sample_profiles = [
                {"name":"Alice Student","age":20,"occupation":"student","location":"City"},
                {"name":"Bob Young","age":17,"occupation":"student","location":"City"},
                {"name":"Carol Senior","age":70,"occupation":"retiree","location":"Town"},
                {"name":"Dan Employee","age":35,"occupation":"engineer","location":"City"}
            ]
        st.markdown("Sample profiles (you can edit the JSON file `sample_profiles.json` to add yours.)")
        st.write(sample_profiles)

        # Run matching across all sample profiles and show table/heatmap
        if st.button("Run analysis on sample profiles"):
            rows = []
            heur_scores = []
            sem_scores = []
            for prof in sample_profiles:
                comb = combined_match(policy["extracted"], prof, semantic_threshold=semantic_thresh)
                matched_rules = [c for c in comb["combined"] if c["heuristic_matched"] or c["semantic_matched"]]
                rows.append({
                    "profile": prof["name"],
                    "age": prof.get("age"),
                    "occupation": prof.get("occupation"),
                    "matched_rules_count": len(matched_rules),
                    "total_heuristic_score": sum(c["heuristic_score"] for c in comb["combined"]),
                    "avg_semantic_score": sum(c["semantic_score"] for c in comb["combined"])/max(1,len(comb["combined"]))
                })
                heur_scores.append([c["heuristic_score"] for c in comb["combined"]])
                sem_scores.append([c["semantic_score"] for c in comb["combined"]])

            df = pd.DataFrame(rows)
            st.subheader("Profile match summary")
            st.dataframe(df)

            # Bar chart: matched rules counts
            st.bar_chart(df.set_index("profile")["matched_rules_count"])

            # Heatmap of matched rules (binary) across profiles
            matrix = []
            rule_names = [c["rule"] for c in combined_match(policy["extracted"], sample_profiles[0])["combined"]]
            for prof in sample_profiles:
                comb = combined_match(policy["extracted"], prof, semantic_threshold=semantic_thresh)
                row = [1 if (c["heuristic_matched"] or c["semantic_matched"]) else 0 for c in comb["combined"]]
                matrix.append(row)
            mat_df = pd.DataFrame(matrix, index=[p["name"] for p in sample_profiles], columns=[f"R{i}" for i in range(len(rule_names))])
            st.subheader("Matched rules heatmap (rows=profiles, cols=rules)")
            fig2, ax2 = plt.subplots(figsize=(10, max(2, len(sample_profiles)*0.6)))
            im2 = ax2.imshow(mat_df.values, cmap="Greens", aspect="auto")
            ax2.set_yticks(range(len(sample_profiles)))
            ax2.set_yticklabels([p["name"] for p in sample_profiles])
            ax2.set_xticks(range(len(rule_names)))
            ax2.set_xticklabels([f"{i}" for i in range(len(rule_names))], rotation=90)
            fig2.colorbar(im2, ax=ax2)
            st.pyplot(fig2)

            # RMSE between heuristic and semantic scores (per profile)
            rmses = []
            for hs, ss in zip(heur_scores, sem_scores):
                # pad if needed
                n = max(len(hs), len(ss))
                hs2 = hs + [0.0]*(n-len(hs))
                ss2 = ss + [0.0]*(n-len(ss))
                rmses.append(rmse(hs2, ss2))
            rdf = pd.DataFrame({"profile":[p["name"] for p in sample_profiles], "heur_sem_rmse": rmses})
            st.subheader("RMSE between heuristic scores and semantic scores")
            st.dataframe(rdf)
            st.line_chart(rdf.set_index("profile")["heur_sem_rmse"])

            # Show top semantic hits for first profile as example
            st.subheader("Top semantic matches for first sample profile")
            top = semantic_match_profile(policy["extracted"], sample_profiles[0], top_k=5)
            st.write(top["top_k"])

        # allow user to download extracted policy JSON
        st.markdown("---")
        st.markdown("Download policy JSON:")
        st.markdown(f"[Download policy JSON]({get_download_link_str(policy['extracted'], filename=policy['name']+'.json')})")
