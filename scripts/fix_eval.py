p = "src/ui/pages/evaluation.py"
s = open(p, encoding="utf-8").read()
old = """            st.dataframe(df.style.format({c: "{:.4f}" for c in
                                          ["Accuracy", "Macro F1", "Weighted F1"]})
                         .background_gradient(cmap="Greens", subset=["Macro F1"]),
                         use_container_width=True, hide_index=True)

            c1, c2 = st.columns(2)"""
new = """            st.dataframe(df.style.format({c: "{:.4f}" for c in
                                          ["Accuracy", "Macro F1", "Weighted F1"]})
                         .background_gradient(cmap="Greens", subset=["Macro F1"]),
                         use_container_width=True, hide_index=True)

            # ---- classical vs embedding comparison
            import json as _json
            from pathlib import Path as _Path
            _cmp = _Path("reports/metrics/classification_comparison.json")
            if _cmp.exists():
                cmp = _json.loads(_cmp.read_text(encoding="utf-8"))
                st.markdown("#### Classical vs embedding-based classification")
                cdf = pd.DataFrame([
                    {"Model": cmp["classical"]["model"],
                     "Accuracy": cmp["classical"]["accuracy"],
                     "Macro F1": cmp["classical"]["macro_f1"],
                     "Weighted F1": cmp["classical"]["weighted_f1"]},
                    {"Model": cmp["embedding"]["model"],
                     "Accuracy": cmp["embedding"]["accuracy"],
                     "Macro F1": cmp["embedding"]["macro_f1"],
                     "Weighted F1": cmp["embedding"]["weighted_f1"]},
                ])
                st.dataframe(cdf.style.format({c: "{:.4f}" for c in
                                               ["Accuracy", "Macro F1", "Weighted F1"]}),
                             use_container_width=True, hide_index=True)
                st.caption(
                    "Embedding classifier: SGD (modified Huber) on 384-dim MiniLM "
                    "embeddings, 5k-row sample. Classical TF-IDF+SVM wins on this "
                    "short-text, many-class task.")

            c1, c2 = st.columns(2)"""
assert old in s, "pattern not found"
s = s.replace(old, new)
open(p, "w", encoding="utf-8").write(s)
print("done")
PY