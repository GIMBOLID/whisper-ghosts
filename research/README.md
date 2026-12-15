# Research: where the ghosts come from

Notes from experiments inside Whisper large-v3-turbo (the q8_0 ggml file used by
whisper.cpp), December 2026. They were run on the author's own call recordings,
mostly Russian; the recordings stay private and only aggregate numbers are
given here. The code still has machine-specific paths and will be published
once it is cleaned up and the model patch has been checked by ear.

Treat everything below as early results: few meetings, one language, one model.

## 1. The model knows when it hears nothing

Whisper's own "no speech" output is useless with turbo: on pure silence it reads
0.0000. Inside the model the information is there.

- A single direction in the decoder's hidden state, found from 5 silent and 5
  speech windows, separated **10 of 10** new windows correctly, with a wide
  margin (about -1 for silence, +1 for speech).
- The same idea applied to the encoder, frame by frame, agreed with a separate
  speech detector (Silero VAD): area under the curve 0.94-1.00 in encoder
  layers 8-16.
- On a full one-hour meeting the direction, unchanged, flagged 90% of invented
  lines that had no voice under them, and 1% of real speech, when the previous
  text was left out. With the previous text it flagged 71% and 4%: **the
  model's own earlier text drowns out "I hear nothing"**.

## 2. Switching parts off does not cure it

- Silencing attention heads one at a time, or whole layers of the four-layer
  decoder, never made the model stay quiet on silence (best: 7% chance to stop,
  from 0.5%), while speech got worse. All text-attention heads off at once
  raised it to 38%, but by then speech fell apart. In large-v3 three heads carry most of the
  problem ([Calm-Whisper](https://arxiv.org/abs/2505.12969)); turbo squeezed the
  decoder from 32 layers to 4 and the habit seems spread out.
- Tracing each written word back through the network (activation x gradient):
  a ghost is broken by switching off 20-200 of its strongest decoder neurons,
  but it takes 5 000 or more of the 20 480 to produce it. Real speech looks the
  same: about 200 to break it. Neurons that push ghosts also help ordinary
  words, so cutting them costs speech (200 cut: 45% of ghosts left, 93% of
  speech words unchanged; 1 000 cut: none left, 50% unchanged).
- With the sound replaced by silence, 92% of ghosts still appear and 0% of real
  lines do. Without the previous text, 60% of ghosts still appear.

## 3. One hand-made neuron

The least busy neuron of the last decoder layer was rewritten to read the
"silence" direction and push towards end-of-text. That changes 0.002% of the
file's bytes, and plain `whisper-cli` runs the copy. Five of the worst call
tracks, 10 minutes:

|                        | Speech written | Hidden by ghosts | Missed | Known ghosts | Lines on silence |
|------------------------|---------------:|-----------------:|-------:|-------------:|-----------------:|
| Original               |           62 s |             57 s |    0 s |           23 |               21 |
| Neuron                 |           91 s |             22 s |    6 s |            8 |               15 |
| `-mc 0`                |          108 s |              9 s |    2 s |            7 |                7 |
| Neuron and `-mc 0`     |          108 s |              3 s |    8 s |            2 |                1 |

Most of the recovered speech comes from `-mc 0`; the neuron removes most of the
remaining ghosts. About 6 s that were hidden became missing: an answering
machine at the start of one call.

## 4. Retraining 200 neurons

Only 200 of the decoder's 20 480 memory neurons were trained, everything else
frozen: 512 000 numbers, 0.063% of the model, about 7 minutes on a laptop.
Training on three hour-long meetings; the right answer on windows with no voice
to the end was "stop", and on speech it was whatever the original model wrote.
Testing on two meetings it had never seen (1.7 hours, both tracks), with the
usual 30-second windows and previous text:

|                  | Ghosts | Minutes under ghosts | Speech written | Speech missed |
|------------------|-------:|---------------------:|---------------:|--------------:|
| Original         |    160 |                 49.9 |         92-93% |      3.9-4.8% |
| 200 neurons      |      1 |                  0.5 |         98-99% |      0.8-1.0% |
| 200 random ones  |      2 |                  1.0 |         96-98% |      1.6-1.8% |

94-97% of the original's words were kept; most new words appear where someone
is talking, which fits speech that ghosts used to hide.

**Surprise:** 200 randomly chosen neurons learned almost as well. Which neurons
are trained matters little for this fix; the tracing explains the ghosts but is
not needed to remove them.

**Caveat:** the labels and the measuring stick both come from the same speech
detector, so the model may have learned to imitate the detector's mistakes.
Nobody has yet listened to the places where the retrained model differs.

## Next

1. Listen to the places where the retrained model differs from the original.
2. Put the change into a ggml file and measure it in plain whisper-cli.
3. Repeat on public meeting recordings and other languages.
