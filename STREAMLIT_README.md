# 🎵 Instrument Recognition Streamlit App

A web-based interface for the Instrument Recognition AI model that allows users to upload audio files and get real-time predictions.

## Features

- 🎧 **Audio Upload**: Upload .wav audio files for analysis
- 📊 **Visualizations**: View waveforms and mel-spectrograms
- 🎯 **Predictions**: Get instant instrument predictions with confidence scores
- 📈 **Detailed Results**: See confidence scores for all instrument classes
- 🎨 **Beautiful UI**: Modern, user-friendly interface

## Supported Instruments

The model can recognize 11 instrument families:
- Bass
- Brass
- Flute
- Guitar
- Keyboard
- Mallet
- Organ
- Reed
- String
- Synth Lead
- Vocal

## Installation

1. **Install dependencies:**
```bash
pip install -r requirements.txt
```

2. **Ensure you have a trained model:**
   - The app automatically loads the most recent model from `models/` directory
   - Train a model first using `Instrument_Recognition.ipynb` if needed

## Running the App

### Option 1: Standard Run
```bash
streamlit run app.py
```

### Option 2: Custom Port
```bash
streamlit run app.py --server.port 8501
```

### Option 3: Network Access
```bash
streamlit run app.py --server.address 0.0.0.0
```

The app will open in your default browser at `http://localhost:8501`

## Usage

1. **Upload Audio**: Click "Browse files" and select a .wav audio file
2. **View Visualizations**: See the waveform and mel-spectrogram of your audio
3. **Get Prediction**: View the predicted instrument with confidence score
4. **Analyze Results**: Check detailed confidence scores for all instrument classes

## Tips for Best Results

- Use **4-second** audio clips for optimal performance
- Ensure audio is in **.wav format** at 16kHz sample rate
- Use **isolated instrument** sounds (minimal background noise)
- Try different samples to see model confidence variations

## Technical Details

- **Model**: Convolutional Neural Network (CNN)
- **Input**: 128x128 mel-spectrogram
- **Sample Rate**: 16kHz
- **Processing**: Automatic feature extraction with librosa
- **Framework**: TensorFlow/Keras

## Troubleshooting

### No Model Found Error
- Train a model first using the Jupyter notebook
- Ensure model files exist in `models/` directory

### Audio Processing Error
- Check audio format (must be .wav)
- Ensure audio file is not corrupted
- Try shorter audio clips (< 10 seconds)

### Module Import Error
```bash
pip install -r requirements.txt --upgrade
```

## Development

To modify the app:
1. Edit `app.py` for UI/functionality changes
2. Update `config.py` for configuration changes
3. Modify model architecture in `src/model.py`

## Project Structure

```
insut/
├── app.py                          # Streamlit application
├── config.py                       # Configuration file
├── models/                         # Trained model storage
│   └── instrument_cnn_model_*.h5
├── src/                            # Source modules
│   ├── model.py
│   ├── data_loader.py
│   └── evaluate.py
└── requirements.txt                # Dependencies
```

## License

This project is part of the Instrument Recognition system.

## Support

For issues or questions:
1. Check the logs in the terminal where Streamlit is running
2. Verify all dependencies are installed
3. Ensure the model file exists and is accessible

---

**Enjoy classifying instruments! 🎵**
