# Face Recognition System

A Flask-based face recognition system that identifies people from uploaded photos using local face encoding database.

## Features

- Upload photos to identify people
- Add new people to the database with multiple photos
- Multiple face detection support
- Confidence scores for matches
- Modern web interface

## Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

> **Note:** On Windows, `face_recognition` requires dlib which can be tricky to install. If you encounter issues, try:
> ```bash
> pip install cmake
> pip install dlib
> pip install face_recognition
> ```

### 2. Add Photos to Database

Create folders in `known_people/` for each person and add their photos:

```
known_people/
├── john/
│   ├── photo1.jpg
│   ├── photo2.jpg
│   └── photo3.jpg
├── alice/
│   ├── photo1.jpg
│   └── photo2.jpg
└── bob/
    └── photo1.jpg
```

For best results, use 5-10 clear photos per person with different:
- Lighting conditions
- Facial expressions
- Angles

### 3. Generate Face Encodings

```bash
python encode_faces.py
```

This creates `encodings.pkl` which stores the face encodings.

### 4. Run the Application

```bash
python app.py
```

Open http://localhost:5000 in your browser.

## Usage

### Recognize a Face
1. Go to the home page
2. Click "Choose an image" and select a photo
3. Click "Recognize Face"
4. View the results with name and confidence

### Add a New Person
1. Click "Add Person" in the navigation
2. Enter the person's name
3. Select multiple photos (5-10 recommended)
4. Click "Add to Database"

The system will automatically encode the new face(s).

## Project Structure

```
face-recognition/
├── app.py              # Flask application
├── face_engine.py      # Recognition logic
├── encode_faces.py     # Encoding generator
├── requirements.txt    # Dependencies
├── known_people/       # Face database (add photos here)
├── encodings.pkl      # Generated encodings
├── static/
│   ├── css/style.css   # Styles
│   └── uploads/        # Temporary uploads
└── templates/
    ├── index.html      # Main page
    └── add_person.html # Add person page
```

## How It Works

1. **Encoding Phase**: Photos in `known_people/` are converted to 128-dimensional face encodings
2. **Recognition Phase**: Uploaded photos are encoded and compared using Euclidean distance
3. **Matching**: Faces with distance < 0.6 are considered matches; the closest match name is returned

## Troubleshooting

### "No face detected"
- Ensure the photo shows a clear, front-facing face
- Try with better lighting
- Check that the face is not too small or partially obscured

### "No known faces in database"
- Run `python encode_faces.py` first
- Check that photos exist in `known_people/<name>/` folders

### Installation issues
- On Windows, you may need Visual Studio Build Tools for dlib
- Consider using conda: `conda install -c conda-forge dlib face-recognition`
