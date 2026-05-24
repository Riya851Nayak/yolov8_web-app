from django.shortcuts import render
from django.core.files.storage import FileSystemStorage
from ultralytics import YOLO
import os
import cv2
from django.conf import settings

# YOLO model load karein
model = YOLO('yolov8s.pt')

def index(request):
    if request.method == 'POST' and request.FILES['image']:
        myfile = request.FILES['image']
        fs = FileSystemStorage()

        # Image save karein
        filename = fs.save(myfile.name, myfile)
        input_path = os.path.join(settings.MEDIA_ROOT, filename)

        # Detection run karein
        results = model(input_path, conf=0.5)

        # Result save karein
        res_plotted = results[0].plot()
        output_filename = 'detected_' + filename
        output_path = os.path.join(settings.MEDIA_ROOT, output_filename)
        cv2.imwrite(output_path, res_plotted)

        return render(request, 'index.html', {
            'input_url': fs.url(filename),
            'output_url': fs.url(output_filename)
        })

    return render(request, 'index.html')


from django.shortcuts import render

# Create your views here.
