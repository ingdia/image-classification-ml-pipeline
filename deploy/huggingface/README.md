---
title: Financial Document Classifier
emoji: 📄
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
short_description: Classifies scanned loan documents into 9 types
---

# Financial Document Classifier

End-to-end ML pipeline (MobileNetV2, TensorFlow, FastAPI, React) that classifies the scanned documents a
lender receives with a credit application into 9 types: budget, email, form, handwritten, invoice, letter,
memo, questionnaire and resume.

* Dashboard: this page. Predict, data visualisations, upload & retrain, model performance.
* API documentation: [`/docs`](./docs)
* Source code, notebook and results: https://github.com/ingdia/image-classification-ml-pipeline
