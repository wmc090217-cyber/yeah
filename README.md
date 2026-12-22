# AI Music Recommender

A Korean Streamlit app that recommends Spotify tracks from a song or artist, a mood, or a listening situation.

## Run locally

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

The app needs `spotify-tracks-dataset.csv` and the two MediaPipe models in `models/`:

- `models/bert_classifier.tflite`
- `models/universal_sentence_encoder.tflite`

## Deploy as a website

GitHub stores the source code; it does not run this Streamlit app by itself. To host the app, deploy the GitHub repository through [Streamlit Community Cloud](https://share.streamlit.io/): connect your GitHub account, choose this repository and branch, set the app file to `app.py`, then deploy. Keep the dataset and required model files in the repository so the hosted app can load them.

The unused multilingual ONNX model folders are excluded because this app does not load them and their files exceed GitHub's regular file-size limit.
