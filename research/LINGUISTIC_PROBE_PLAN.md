# Linguistic Surface-Feature Probe Plan

## Question

Can a simple classifier recover byte-level language categories from ECHO's learned concept activations and recurrent states on unseen text?

This is a diagnostic of information available in frozen representations. It is not a test of semantic understanding.

## Corpus design

- Alice's Adventures in Wonderland (Lewis Carroll): fiction.
- The Wonderful Wizard of Oz (L. Frank Baum): fiction by a different author.
- On the Origin of Species, first edition (Charles Darwin): science nonfiction.

Each book is split by chapter. The final chapters are held out from ECHO training and from probe fitting. The third corpus adds a different author and a different text type. Project Gutenberg identifies ebook #1228 as public domain in the USA: https://www.gutenberg.org/ebooks/1228.

## Prediction task

For each current input byte, predict the category of the *next* UTF-8 byte. Categories are mutually exclusive and exhaustive:

1. whitespace (ASCII tab/newline/vertical tab/form feed/carriage return/space)
2. ASCII punctuation
3. ASCII digit
4. ASCII uppercase letter
5. ASCII lowercase letter
6. other ASCII byte
7. non-ASCII UTF-8 byte

This is deliberately a surface-feature task. It avoids pretending that byte categories are part-of-speech or semantic concepts.

## Frozen representations and controls

For each paired seed, train ECHO on the training split using the existing next-byte objective. Freeze ECHO, then collect sequential representations with recurrent state carried across chunks and reset at the start of the held-out split.

Train independent linear classifiers on:
- concept-slot activation vector only;
- recurrent hidden state only;
- concept activations concatenated with recurrent state;
- one-hot identity of the current input byte.

Also report a majority-class baseline. The current-byte baseline controls for surface information directly present in the input. The probe never updates ECHO.

The probe is trained on sampled positions from the training text and evaluated on sampled positions from held-out chapters. Report accuracy, balanced accuracy, macro-F1, and per-class precision/recall/F1 with class supports. Aggregate over five paired seeds.

## Interpretation rules

- Beating the majority baseline alone is weak evidence; class balance matters.
- Compare concept-only features with hidden-state and current-byte baselines.
- If concept activations do not beat current-byte identity, do not claim they add useful linguistic information.
- If recurrent state wins but concept activations do not, the information may primarily live in the recurrent pathway.
- If concatenated features improve over recurrent state alone, concept activations may add decodable information, but that still does not show the language model causally uses it.
- High probe scores show information is extractable by a linear readout, not that ECHO understands or uses the feature.
- These labels are deterministic surface categories. They do not establish semantic concepts or compositional language understanding.

## Controls and limitations

- ECHO remains frozen during probe training.
- Probe complexity is fixed to a linear classifier; results are about linear accessibility.
- Sampling is deterministic per seed and capped to bound runtime.
- Each corpus is evaluated independently; no cross-corpus transfer is claimed.
- Chapter holdouts are contiguous and may retain author/style regularities.
- Three books are still a small sample.
- Byte categories are easy, low-level targets. A later experiment should use independently annotated word-level syntax or morphology before making stronger linguistic claims.
- Probe results are not causal interventions. A separate intervention experiment would be needed to test whether changing a slot changes ECHO's own predictions in a selective way.
