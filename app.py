import gradio as gr
from pipeline import run


def process(audio, nllb_model):
    if audio is None:
        raise gr.Error("Please upload or record an audio file.")

    print("Audio input:", audio, "| NLLB:", nllb_model)
    return run(str(audio), nllb_variant=nllb_model)


demo = gr.Interface(
    fn=process,
    inputs=[
        gr.Audio(
            sources=["upload", "microphone"],
            type="filepath",
            label="English Audio",
        ),
        gr.Dropdown(
            choices=[
                ("Original NLLB", "original"),
                ("A14 Fine-Tuned NLLB", "a14"),
            ],
            value="original",
            label="Translation model",
        ),
    ],
    outputs=[
        gr.Textbox(label="English Transcript"),
        gr.Textbox(label="Korean Translation"),
        gr.Audio(label="Korean Audio"),
    ],
    title="Local Voice Translator",
    description="English speech to Korean speech, running locally.",
)

demo.launch(server_name="127.0.0.1", share=False)