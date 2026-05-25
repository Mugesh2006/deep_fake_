import base64
import os
import tempfile

from django.shortcuts import render

from src.pretrained_detector import DeepfakeDetector


DETECTOR = None


def get_detector():
    global DETECTOR
    if DETECTOR is None:
        try:
            DETECTOR = DeepfakeDetector()
        except Exception:
            DETECTOR = None
    return DETECTOR


def encode_image_base64(image_path):
    try:
        with open(image_path, 'rb') as f:
            encoded = base64.b64encode(f.read()).decode('utf-8')
        return f"data:image/jpeg;base64,{encoded}"
    except Exception:
        return None


def predict_image(image_path):
    detector = get_detector()
    if detector is None:
        return {
            'error': 'Deepfake detector is not available.',
            'label': None,
            'confidence': None,
            'real_prob': None,
            'fake_prob': None,
            'accuracy': None,
            'image_data': None,
            'ensemble_details': None,
        }

    detector_result = detector.predict_image(image_path)
    if detector_result.get('status') != 'success':
        return {
            'error': detector_result.get('error', 'Unknown error'),
            'label': None,
            'confidence': None,
            'real_prob': None,
            'fake_prob': None,
            'accuracy': None,
            'image_data': None,
            'ensemble_details': None,
        }

    real_score = detector_result.get('real_score', 0.0)
    fake_score = detector_result.get('fake_score', 0.0)
    confidence_score = detector_result.get('confidence_score', 0.0)

    return {
        'label': detector_result.get('prediction'),
        'confidence': f"{confidence_score * 100:.2f}%",
        'accuracy': f"{detector.model_accuracy:.1f}%",
        'accuracy_value': int(detector.model_accuracy),
        'real_prob': f"{real_score * 100:.2f}%",
        'fake_prob': f"{fake_score * 100:.2f}%",
        'real_value': int(real_score * 100),
        'fake_value': int(fake_score * 100),
        'image_data': encode_image_base64(image_path),
        'error': None,
        'ensemble_details': {
            'model': 'EfficientNet-B0',
            'trained': 'Yes' if detector.trained else 'No',
        },
    }


def index(request):
    context = {'show_result': False}
    if request.method == 'POST':
        image = request.FILES.get('image')
        if image is None:
            context['error'] = 'Please upload an image file.'
        else:
            suffix = os.path.splitext(image.name)[1] or '.jpg'
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                for chunk in image.chunks():
                    tmp.write(chunk)
                tmp_path = tmp.name

            try:
                prediction = predict_image(tmp_path)
                context.update(prediction)
                context['file_name'] = image.name
                context['show_result'] = True
            finally:
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

    return render(request, 'detector/index.html', context)
