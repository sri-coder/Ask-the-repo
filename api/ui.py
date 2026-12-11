"""Gradio demo: paste an error or question -> likely files, similar past
issues, and (optionally) a cited answer.

    ATR_CONFIG=configs/ast_hybrid_rerank.yaml python app.py
"""
import gradio as gr

from rag.pipeline import RAGPipeline, source_label

EXAMPLES = [
    "Why does KMeans raise a ValueError when n_init='auto' and init is an array?",
    "Where is the validation of sample_weight implemented?",
    "Has a bug with StandardScaler and sparse matrices been reported before?",
]


def build_demo(pipe: RAGPipeline) -> gr.Blocks:
    can_generate = pipe.provider is not None

    def run(question: str, generate: bool):
        if not question or len(question.strip()) < 3:
            return "Type a question first.", [], ""
        hits = pipe.retrieve(question)
        files = "\n".join(f"{i}. `{f}`" for i, f in enumerate(pipe.likely_files(hits, 5), 1)) or "_none found_"
        table = [[h["rank"], h["kind"], source_label(h), h["text"][:160].replace("\n", " ")] for h in hits[:10]]
        answer = ""
        if generate and can_generate:
            try:
                res = pipe.ask(question)
                answer = res["answer"]
            except Exception as exc:
                answer = f"_Generation failed: {exc}_"
        return files, table, answer

    with gr.Blocks(title="Ask the Repo") as demo:
        gr.Markdown("# Ask the Repo\nSearch scikit-learn's code, docs, and issue history.")
        q = gr.Textbox(label="Question or error message", lines=4)
        gen = gr.Checkbox(label="Generate an answer (needs an LLM)", value=can_generate,
                          interactive=can_generate)
        btn = gr.Button("Search", variant="primary")
        files_out = gr.Markdown(label="Likely files")
        answer_out = gr.Markdown(label="Answer")
        table_out = gr.Dataframe(headers=["#", "kind", "source", "snippet"], wrap=True)
        gr.Examples(EXAMPLES, inputs=q)
        btn.click(run, [q, gen], [files_out, table_out, answer_out])
    return demo
