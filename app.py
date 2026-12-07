import gradio as gr
from pipeline import run


def process(audio, direction, nllb_model, use_input_as_ref):
    if audio is None:
        raise gr.Error("Please upload or record an audio file.")

    ref_label = "input" if use_input_as_ref else "default"
    print(
        "Audio input:", audio,
        "| Direction:", direction,
        "| NLLB:", nllb_model,
        "| Ref:", ref_label,
    )
    try:
        return run(
            str(audio),
            nllb_variant=nllb_model,
            use_input_as_ref=use_input_as_ref,
            direction=direction,
        )
    except ValueError as e:
        raise gr.Error(str(e)) from e


demo = gr.Interface(
    fn=process,
    inputs=[
        gr.Audio(
            sources=["upload", "microphone"],
            type="filepath",
            label="Source audio",
        ),
        gr.Dropdown(
            choices=[
                ("English → Korean", "en_to_ko"),
                ("Korean → English", "ko_to_en"),
            ],
            value="en_to_ko",
            label="Direction",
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
        gr.Textbox(label="Source transcript"),
        gr.Textbox(label="Translation"),
        gr.Audio(label="Translated speech"),
    ],
    title="Local Voice Translator",
    description=(
        "Bidirectional English ↔ Korean speech translation, running locally. "
        "Check the box to clone from your source clip, or uncheck for the built-in default voice."
    ),
)

demo.launch(server_name="127.0.0.1", share=False)