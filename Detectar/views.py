from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from ultralytics import YOLO
import easyocr
import cv2
import numpy as np

# Cargar los modelos UNA sola vez (optimización)
model = YOLO("model/license_plate_detector.pt")
reader = easyocr.Reader(['en'])

@csrf_exempt
def detectar_placa(request):
    if request.method != "POST":
        return JsonResponse({"error": "Solo se permite POST"}, status=400)

    if "imagen" not in request.FILES:
        return JsonResponse({"error": "No enviaste la imagen"}, status=400)

    # Obtener imagen
    file = request.FILES["imagen"]
    img_bytes = file.read()

    # Convertir a array para OpenCV
    np_arr = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    # Ejecutar detección YOLO
    results = model(img)
    placa_texto = None

    for r in results:
        for box in r.boxes:
            cls = r.names[int(box.cls)]

            if cls == "license_plate":
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                # Recortar placa
                placa_crop = img[y1:y2, x1:x2]

                # Leer OCR
                ocr_result = reader.readtext(placa_crop)

                if len(ocr_result) > 0:
                    placa_texto = ocr_result[0][1]
                else:
                    placa_texto = "No se pudo leer"

    return JsonResponse({"placa": placa_texto})
