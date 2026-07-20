# Exclusive Car Analysis

A modular Computer Vision project designed for real-time vehicle tracking and counting. This system employs a hybrid approach combining background subtraction (MOG2) for motion detection and a pre-trained MobileNet SSD v2 model for accurate vehicle classification.

## 🛠️ What did I use?
I used a pre-trained model based on the COCO dataset. You can find the resource files at this link: 
👉 [GitHub Releases v1.0.0](https://github.com/LorenzoAerospace/vehicle-tracking-cv/releases/tag/v1.0.0)

## 📥 How to use the dataset?
1. Create a folder named `input`.
2. Insert all the files downloaded from the link above into the `input` folder.

## ⚙️ How does it work?
The approach used in this algorithm is based on background subtraction and a defined counting area (ROI) to track the number of cars passing through it. 
* It assigns unique IDs to vehicles to ensure they are counted only once when entering the area.
* It filters objects matching the `car` class name.
* The `confidence` parameter determines how certain the model must be to classify an object as a car.
