# Contributing

Bug reports, measurements on other machines and models, and fixes are welcome.

## Measurements
A result is useful with: model file and quantization, GPUs, PCIe links, driver, context, and at least two series alternated with the reference. Please also send the results that show no gain.

## Code
```
pip install -e .
python -m unittest discover -t . -s tests
```
- Python 3.10 or newer, no dependency besides NumPy.
- A text for the user is written in both languages where it is used: `tr("French", "English")`. A test finds the ones that were forgotten.
- What depends on the operating system goes in `gartymoe/system.py`.
- An option of the engine is off by default, and the output of the engine does not change when it is off.
- A change must not reduce the context, the quantization or the number of experts that the router selects.
- `engine/README.md` explains how to change the engine and make the patch again.

## Privacy
No conversation, prompt history, activity profile, IP address or personal path in an issue, a log or a commit.
