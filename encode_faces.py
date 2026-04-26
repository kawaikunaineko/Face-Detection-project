import os
import pickle
from deepface import DeepFace
import numpy as np

KNOWN_PEOPLE_DIR = "known_people"
ENCODINGS_FILE = "encodings.pkl"

def load_known_faces():
    known_encodings = []
    known_names = []
    
    if not os.path.exists(KNOWN_PEOPLE_DIR):
        os.makedirs(KNOWN_PEOPLE_DIR)
        print(f"Created {KNOWN_PEOPLE_DIR} directory. Add photos of people to encode.")
        return [], []
    
    for person_name in os.listdir(KNOWN_PEOPLE_DIR):
        person_dir = os.path.join(KNOWN_PEOPLE_DIR, person_name)
        
        if not os.path.isdir(person_dir):
            continue
            
        print(f"Encoding photos for: {person_name}")
        
        for image_file in os.listdir(person_dir):
            image_path = os.path.join(person_dir, image_file)
            
            try:
                embedding = DeepFace.represent(img_path=image_path, model_name='VGG-Face', enforce_detection=False)
                if embedding and len(embedding) > 0:
                    if isinstance(embedding, list):
                        encoding = np.array(embedding[0]['embedding'])
                    else:
                        encoding = np.array(embedding['embedding'])
                    known_encodings.append(encoding)
                    known_names.append(person_name)
                    print(f"  - Encoded: {image_file}")
                else:
                    print(f"  - No face found in: {image_file}")
                    
            except Exception as e:
                print(f"  - Error processing {image_file}: {e}")
    
    return known_encodings, known_names

def save_encodings(encodings, names):
    encodings_array = [e.tolist() if hasattr(e, 'tolist') else e for e in encodings]
    with open(ENCODINGS_FILE, 'wb') as f:
        pickle.dump({'encodings': encodings_array, 'names': names}, f)
    print(f"\nSaved {len(names)} face encodings to {ENCODINGS_FILE}")

def load_encodings():
    if os.path.exists(ENCODINGS_FILE):
        with open(ENCODINGS_FILE, 'rb') as f:
            data = pickle.load(f)
        encodings = [np.array(e) for e in data['encodings']]
        return encodings, data['names']
    return [], []

def main():
    print("=" * 50)
    print("Face Recognition - Encoding Generator")
    print("=" * 50)
    
    print("\nScanning known_people directory...")
    encodings, names = load_known_faces()
    
    if encodings:
        save_encodings(encodings, names)
        print(f"\nSuccess! Encoded {len(encodings)} faces from {len(set(names))} people.")
        print("\nPeople in database:")
        for name in set(names):
            count = names.count(name)
            print(f"  - {name}: {count} photo(s)")
    else:
        print("\nNo faces encoded. Add photos to known_people/<name>/ folders and run again.")

if __name__ == "__main__":
    main()
