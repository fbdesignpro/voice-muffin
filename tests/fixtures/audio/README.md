# Recognition audio fixture

`voice-muffin.wav` is a contributor-provided recording of the phrase
“voice muffin,” included under the repository license for deterministic
speech-recognition integration tests.

The supplied speech samples are unchanged; the fixture adds 200 ms of leading
silence to represent endpointing pre-roll and make unrestricted Vosk decoding
deterministic. It is uncompressed 16 kHz, mono, 16-bit PCM and is 1.361 seconds
long. Its SHA-256 digest is:

```text
11f798cdcbf5d3031b9fa67056ac3c94b9928481e4b5932024e83db5ed7891e3
```
