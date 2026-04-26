import os
import shutil
from flask import Flask, render_template, request, redirect, url_for, flash, jsonify
from werkzeug.utils import secure_filename
from face_engine import face_engine

app = Flask(__name__)
app.secret_key = 'face-recognition-secret-key-2024'
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'webp'}

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/')
def index():
    people = face_engine.get_all_people()
    return render_template('index.html', people=people)

@app.route('/recognize', methods=['POST'])
def recognize():
    if 'file' not in request.files:
        flash('No file part')
        return redirect(url_for('index'))
    
    file = request.files['file']
    
    if file.filename == '':
        flash('No selected file')
        return redirect(url_for('index'))
    
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        timestamp_filename = f"{os.path.splitext(filename)[0]}_{os.getpid()}{os.path.splitext(filename)[1]}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], timestamp_filename)
        file.save(filepath)
        
        results = face_engine.find_faces_in_image(filepath)
        
        face_engine.reload_encodings()
        
        return render_template('index.html', 
                               results=results, 
                               uploaded_image=timestamp_filename,
                               people=face_engine.get_all_people())
    
    flash('Invalid file type')
    return redirect(url_for('index'))

@app.route('/add_person')
def add_person_page():
    people = face_engine.get_all_people()
    return render_template('add_person.html', people=people)

@app.route('/add_person', methods=['POST'])
def add_person():
    name = request.form.get('name', '').strip()
    
    if not name:
        flash('Please enter a name')
        return redirect(url_for('add_person_page'))
    
    person_dir = os.path.join('known_people', name)
    os.makedirs(person_dir, exist_ok=True)
    
    photos = request.files.getlist('photos')
    saved_count = 0
    
    for i, photo in enumerate(photos):
        if photo and allowed_file(photo.filename):
            ext = photo.filename.rsplit('.', 1)[1].lower()
            filename = f"{name}_{i+1}.{ext}"
            filepath = os.path.join(person_dir, filename)
            photo.save(filepath)
            saved_count += 1
    
    if saved_count > 0:
        import encode_faces
        encodings, names = encode_faces.load_known_faces()
        encode_faces.save_encodings(encodings, names)
        face_engine.reload_encodings()
        flash(f'Added {saved_count} photo(s) for {name}. Encoding complete!')
    else:
        flash('No valid photos were uploaded')
    
    return redirect(url_for('add_person_page'))

@app.route('/api/recognize', methods=['POST'])
def api_recognize():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
    
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        timestamp_filename = f"{os.path.splitext(filename)[0]}_{os.getpid()}{os.path.splitext(filename)[1]}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], timestamp_filename)
        file.save(filepath)
        
        results = face_engine.find_faces_in_image(filepath)
        
        return jsonify({
            'results': results,
            'uploaded_image': timestamp_filename
        })
    
    return jsonify({'error': 'Invalid file type'}), 400

if __name__ == '__main__':
    print("=" * 50)
    print("Face Recognition System Starting...")
    print("=" * 50)
    app.run(debug=True, host='127.0.0.1', port=5000)
