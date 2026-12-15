# Changelog

## 0.2.0 - 2026-12-15

Tested on 9.8 hours of real calls. See the README for the numbers.

### Added
- An outro that repeats a ghost just removed is removed too. Whisper reads its
  own text back and repeats "Продолжение следует..." with 0.95-0.99 confidence.
- Russian phrases seen in real calls: «Корректор А.Кулакова», «Спасибо за
  субтитры Алексею Дубровскому», «Хорошо, спасибо за просмотр» and others.
- README: the two settings that prevent most of the damage, results on real
  calls, and where the project is going.
- `research/` with early results from inside the model, and `ROADMAP.md`.

### Fixed
- Synthetic results in the README: 81% and 57%, not 84% and 60%. Ten test clips
  repeated ones the phrase lists were collected from.

### Notes
- `no_speech_prob` is almost exactly 0 with large-v3-turbo even on silence, so
  that rule never fires with this model.

## 0.1.0 - 2026-12-14

First release.
