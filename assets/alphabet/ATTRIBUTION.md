# Open LSF alphabet model

`letters.json` is copied from the Apache-2.0 project
[CodeEliott/lsf-alphabet](https://github.com/CodeEliott/lsf-alphabet), authored
by Eliott Montagnon and Leonardo (CentraleSupélec), 2026.

- Original model card: <https://huggingface.co/CodeEliott/lsf-alphabet>
- Demo and JavaScript implementation: <https://github.com/CodeEliott/lsf-alphabet>
- Licence: Apache License 2.0. A copy is in
  [LICENSE-APACHE-2.0.txt](LICENSE-APACHE-2.0.txt).

The model recognises the **26 letters of the LSF alphabet of France** from
MediaPipe hand landmarks. It is not an LSFB (Belgian French Sign Language)
model and it is not a sign-language translator. SignBridge ports its feature
extraction and MLP to Python; the weights are unchanged. We did not train it
and cannot reproduce its held-out accuracy because its training hand points
are not published.

External evaluation reported by the authors:

- 93% (118/127 letters) on five YouTube signers held out of training;
- 87% (45/52 tries) on a Deaf signer recorded on their webcam.

These are the authors' numbers, not a SignBridge evaluation. See
[docs/data.md](../../docs/data.md) for the full data and licence record.
