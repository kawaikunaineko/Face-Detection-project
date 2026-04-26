import os
import pickle
import numpy as np
from deepface import DeepFace

ENCODINGS_FILE = "encodings.pkl"
TOLERANCE = 1.4
DEFAULT_IMAGE_DIR = "known_people"

class FaceEngine:
    def __init__(self):
        self.known_encodings = []
        self.known_names = []
        self.load_encodings()
    
    def load_encodings(self):
        if os.path.exists(ENCODINGS_FILE):
            with open(ENCODINGS_FILE, 'rb') as f:
                data = pickle.load(f)
                self.known_encodings = [np.array(e) for e in data['encodings']]
                self.known_names = data['names']
            print(f"Loaded {len(self.known_encodings)} face encodings")
        else:
            print("No encodings found. Run encode_faces.py first!")
    
    def reload_encodings(self):
        self.load_encodings()
    
    def find_faces_in_image(self, image_path):
        results = []
        
        if not self.known_encodings:
            return [{"error": "No known faces in database. Run encode_faces.py first."}]
        
        try:
            embedding = DeepFace.represent(img_path=image_path, model_name='VGG-Face', enforce_detection=False)
            
            if not embedding or len(embedding) == 0:
                return [{"status": "no_face", "message": "No face detected in the image"}]
            
            if isinstance(embedding, list):
                unknown_encoding = np.array(embedding[0]['embedding'])
            else:
                unknown_encoding = np.array(embedding['embedding'])
            
            best_match_index = -1
            best_distance = float('inf')
            
            for i, known_encoding in enumerate(self.known_encodings):
                distance = np.linalg.norm(known_encoding - unknown_encoding)
                if distance < best_distance:
                    best_distance = distance
                    best_match_index = i
            
            if best_distance <= TOLERANCE:
                match_name = self.known_names[best_match_index]
                confidence = round((1 - (best_distance / 2)) * 100, 1)
                results.append({
                    "face_index": 0,
                    "name": match_name,
                    "confidence": confidence,
                    "is_match": True,
                    "location": None
                })
            else:
                results.append({
                    "face_index": 0,
                    "name": "Unknown",
                    "confidence": round((1 - (best_distance / 2)) * 100, 1),
                    "is_match": False,
                    "location": None
                })
            
            return results
            
        except Exception as e:
            return [{"error": str(e)}]
    
    def get_all_people(self):
        if not self.known_names:
            return []
        return list(set(self.known_names))
    
    def get_person_photo_count(self, name):
        return self.known_names.count(name)

face_engine = FaceEngine()
