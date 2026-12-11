"""Entry point for the Gradio demo (also what a Hugging Face Space runs)."""
from api.main import build_pipeline
from api.ui import build_demo

demo = build_demo(build_pipeline())

if __name__ == "__main__":
    demo.launch()
