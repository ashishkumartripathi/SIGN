# legacy/ — original implementation, preserved verbatim

These files are the unmodified source of
https://github.com/314Harsh/Sign-Language-Translator, licensed MIT
(Copyright (c) 2025 314Harsh).

They are kept for three reasons:

1. **Licence compliance.** The MIT notice must travel with the code.
2. **Auditability.** docs/ENGINEERING_AUDIT.md makes specific claims about specific
   lines; the evidence stays in the repository.
3. **Diffability.** The ported preprocessing contract in
   `backend/app/vision/cnn.py` can be compared against `legacy/app.py`.

**Nothing here is imported by the product.** The runtime does not read this
directory. See THIRD_PARTY_NOTICES.md for what was reused and what was not.

Notable: legacy/project.py samples a gesture's meaning with andom.choice, and
legacy/frontend.html fabricates live detections with Math.random(). Neither
behaviour is carried into Signary; both are documented as defects in the audit.
