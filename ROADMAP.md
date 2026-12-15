# Roadmap

## The goal

Speech recognition for meetings and other workplace audio that:

- runs **locally**, on the user's own device, so recordings never leave it;
- works on **modest hardware**, not only on a fast GPU;
- gets the **common words and phrases of everyday work** right, in **many
  languages**;
- **does not invent text**, on silence, music, hold tones or anywhere else.

There are two ways to get there, and this project will try both in order:
correct Whisper itself, then, if that is not enough, build a smaller model of
our own designed for this from the start.

## Stage 1. Clean the output (now)

- [x] Phrase lists in 16 languages, rules that use the model's own confidence
- [x] Measured on real calls, not only on synthetic noise
- [ ] Publish on PyPI
- [ ] More languages from contributors
- [ ] Ready-made hooks for whisper.cpp, faster-whisper and openai-whisper

## Stage 2. Correct the model

Early results are in [research/](research/README.md): a small change inside the
model removed nearly all invented lines on calls it had never seen.

- [ ] Check the retrained model by ear where it differs from the original
- [ ] A tool that applies the correction to a model file the user already has,
      instead of shipping a new model
- [ ] Measure it in plain whisper-cli and in faster-whisper
- [ ] An open benchmark on public meeting recordings, so others can check the
      numbers without access to private calls
- [ ] Other model sizes and languages

## Stage 3. A model of our own for devices

- [ ] Measure how much of Whisper a meeting transcriber really needs
- [ ] A smaller multilingual model, taught by Whisper, that keeps meeting
      vocabulary and drops what meetings do not need
- [ ] Runs on an ordinary laptop CPU and on phones, in real time
- [ ] Built-in "nothing was said" behaviour, so no filter is needed afterwards

## Not planned

- Cloud transcription. Everything stays on the device.
- Speaker identification and summarisation: other tools do this well.
