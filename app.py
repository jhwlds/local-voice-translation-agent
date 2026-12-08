import gradio as gr
from pipeline import run, run_from_transcript
from translate import MODEL_CHOICES


def toggle_reference_voice(use_input_as_ref: bool):
    return gr.update(visible=not use_input_as_ref)


def _ref_path(use_input_as_ref: bool, reference_audio) -> tuple[str, str | None]:
    if not use_input_as_ref and reference_audio is None:
        raise gr.Error(
            "Upload or record a reference voice, or turn on "
            "\"Use input audio as voice reference\"."
        )
    if use_input_as_ref:
        return "input", None
    return "upload", str(reference_audio)


def process(audio, direction, nllb_model, use_input_as_ref, reference_audio):
    if audio is None:
        raise gr.Error("Please upload or record an audio file.")

    ref_label, ref_path = _ref_path(use_input_as_ref, reference_audio)
    print(
        "Audio input:", audio,
        "| Direction:", direction,
        "| NLLB:", nllb_model,
        "| Ref:", ref_label,
    )
    try:
        source, translated, speech = run(
            str(audio),
            nllb_variant=nllb_model,
            use_input_as_ref=use_input_as_ref,
            direction=direction,
            ref_audio=ref_path,
        )
        stored_ref = str(reference_audio) if reference_audio is not None else None
        return source, translated, speech, str(audio), stored_ref
    except (ValueError, RuntimeError, OSError) as e:
        raise gr.Error(str(e)) from e


def reprocess_from_transcript(
    audio,
    source_text,
    direction,
    nllb_model,
    use_input_as_ref,
    reference_audio,
    last_source_audio,
    last_reference_audio,
):
    if not source_text or not str(source_text).strip():
        raise gr.Error("Enter or edit the source transcript first.")

    source_path = audio if audio is not None else last_source_audio
    ref_audio = reference_audio if reference_audio is not None else last_reference_audio

    if use_input_as_ref and not source_path:
        raise gr.Error(
            "Run Submit first, or re-select source audio when using it as the voice reference."
        )

    ref_label, ref_path = _ref_path(use_input_as_ref, ref_audio)
    print(
        "Retranslate from transcript",
        "| Direction:", direction,
        "| NLLB:", nllb_model,
        "| Ref:", ref_label,
    )
    try:
        return run_from_transcript(
            str(source_text),
            str(source_path or ""),
            nllb_variant=nllb_model,
            use_input_as_ref=use_input_as_ref,
            direction=direction,
            ref_audio=ref_path,
        )
    except (ValueError, RuntimeError, OSError) as e:
        raise gr.Error(str(e)) from e


with gr.Blocks(title="Local Voice Translator") as demo:
    gr.Markdown(
        "## Local Voice Translator\n"
        "Bidirectional English ↔ Korean speech translation, running locally. "
        "Clone from your source clip, or upload or record a separate reference voice. "
        "For best results, use the **output language** for the reference (Korean for EN→KO, English for KO→EN)."
    )
    with gr.Row():
        with gr.Column():
            with gr.Row():
                source_audio = gr.Audio(
                    sources=["upload", "microphone"],
                    type="filepath",
                    label="Source audio",
                )
                reference_audio = gr.Audio(
                    sources=["upload", "microphone"],
                    type="filepath",
                    label="Reference voice (~5–15s; speak in output language — KO for EN→KO, EN for KO→EN)",
                    visible=False,
                )
            direction = gr.Dropdown(
                choices=[
                    ("English → Korean", "en_to_ko"),
                    ("Korean → English", "ko_to_en"),
                ],
                value="en_to_ko",
                label="Direction",
            )
            nllb_model = gr.Dropdown(
                choices=MODEL_CHOICES,
                value="original",
                label="Translation model",
            )
            use_input_as_ref = gr.Checkbox(
                label="Use input audio as voice reference",
                value=False,
            )
            submit = gr.Button("Submit", variant="primary")

        with gr.Column():
            source_transcript = gr.Textbox(
                label="Source transcript (editable)",
                lines=8,
                max_lines=12,
                interactive=True,
            )
            retranslate = gr.Button("Update translation from edited transcript")
            translation = gr.Textbox(
                label="Translation",
                lines=8,
                max_lines=12,
            )
            translated_speech = gr.Audio(label="Translated speech")

    last_source_audio = gr.State(value=None)
    last_reference_audio = gr.State(value=None)

    use_input_as_ref.change(
        toggle_reference_voice,
        inputs=use_input_as_ref,
        outputs=reference_audio,
    )
    demo.load(
        toggle_reference_voice,
        inputs=use_input_as_ref,
        outputs=reference_audio,
    )
    shared_inputs = [
        source_audio,
        direction,
        nllb_model,
        use_input_as_ref,
        reference_audio,
    ]
    shared_outputs = [source_transcript, translation, translated_speech]

    submit.click(
        process,
        inputs=shared_inputs,
        outputs=[*shared_outputs, last_source_audio, last_reference_audio],
    )
    retranslate.click(
        reprocess_from_transcript,
        inputs=[
            source_audio,
            source_transcript,
            direction,
            nllb_model,
            use_input_as_ref,
            reference_audio,
            last_source_audio,
            last_reference_audio,
        ],
        outputs=shared_outputs,
    )

demo.launch(server_name="127.0.0.1", share=False)