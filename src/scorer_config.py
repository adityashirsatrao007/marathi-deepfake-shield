"""Runtime constant shared by the baseline and the API.

Wav2Vec2-family anti-spoof models trained on ASVspoof style data almost always
use class index 1 for the SPOOF/fake class and 0 for bonafide/real. If the local
field-validation run shows the opposite, flip this to 0.
"""
SPOOF_LABEL = 1