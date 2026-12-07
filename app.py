import gradio as gr
from pipeline import run


def process(audio, nllb_model, use_input_as_ref):
    if audio is None:
        raise gr.Error("Please upload or record an audio file.")

    ref_label = "input" if use_input_as_ref else "default"
    print("Audio input:", audio, "| NLLB:", nllb_model, "| Ref:", ref_label)
    try:
        return run(
            str(audio),
            nllb_variant=nllb_model,
            use_input_as_ref=use_input_as_ref,
        )
    except ValueError as e:
        raise gr.Error(str(e)) from e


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
        gr.Checkbox(
            label="Use input audio as voice reference",
            value=True,
        ),
    ],
    outputs=[
        gr.Textbox(label="English Transcript"),
        gr.Textbox(label="Korean Translation"),
        gr.Audio(label="Korean Audio"),
    ],
    title="Local Voice Translator",
    description=(
        "English speech to Korean speech, running locally. "
        "Check the box to clone from your English clip, or uncheck for the built-in default voice."
    ),
)

demo.launch(server_name="127.0.0.1", share=False)