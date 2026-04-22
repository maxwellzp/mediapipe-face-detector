import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import cv2 as cv
import time


# https://ai.google.dev/edge/mediapipe/solutions/vision/face_detector/python
# https://ai.google.dev/edge/mediapipe/solutions/vision/face_detector/index#models
# https://colab.research.google.com/github/googlesamples/mediapipe/blob/main/examples/face_detector/python/face_detector.ipynb


def main():

    BaseOptions = mp.tasks.BaseOptions
    FaceDetector = mp.tasks.vision.FaceDetector
    FaceDetectorOptions = mp.tasks.vision.FaceDetectorOptions
    VisionRunningMode = mp.tasks.vision.RunningMode

    # Create a face detector instance with the video mode:
    options = FaceDetectorOptions(
        base_options=BaseOptions(
            model_asset_path="./model/blaze_face_short_range.tflite"
        ),
        running_mode=VisionRunningMode.VIDEO,
        min_detection_confidence=0.5,
    )
    with FaceDetector.create_from_options(options) as face_detector:
        # Use OpenCV’s VideoCapture to load the input video.
        cap = cv.VideoCapture(0)

        # Load the frame rate of the video using OpenCV’s CV_CAP_PROP_FPS
        fps = cap.get(cv.CAP_PROP_FPS)

        if not cap.isOpened():
            print("Cannot open camera")
            raise RuntimeError("Cannot open camera")

        start_time = time.time()

        while True:
            # Loop through each frame in the video using VideoCapture#read()
            ret, open_cv_frame = cap.read()
            frame_height, frame_width = open_cv_frame.shape[:2]

            if not ret:
                print("Can't receive frame.")
                break

            # # Convert the frame received from OpenCV to a MediaPipe’s Image object.
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=open_cv_frame)

            frame_timestamp_ms = int((time.time() - start_time) * 1000)

            # Perform face detection on the provided single image.
            # The face detector must be created with the video mode.
            face_detector_result = face_detector.detect_for_video(
                mp_image, frame_timestamp_ms
            )

            print("**********************************************")
            print(face_detector_result)
            print("**********************************************")

            if face_detector_result.detections is not None:
                for detection in face_detector_result.detections:

                    bbox = detection.bounding_box
                    x = bbox.origin_x
                    y = bbox.origin_y
                    width = bbox.width
                    height = bbox.height

                    start_point = x, y
                    end_point = x + width, y + height

                    cv.rectangle(open_cv_frame, start_point, end_point, (0, 0, 255), 2)

                    for keypoint in detection.keypoints:
                        px = int(keypoint.x * frame_width)
                        py = int(keypoint.y * frame_height)

                        cv.circle(open_cv_frame, (px, py), 2, (0, 0, 255), -1)

                    score = round(detection.categories[0].score, 2)
                    cv.putText(
                        open_cv_frame,
                        f"score: {score}",
                        (x, y - 10),
                        cv.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 255, 0),
                        2,
                    )

            # DetectionResult(detections=[Detection(bounding_box=BoundingBox(origin_x=193, origin_y=144, width=198, height=198), categories=[Category(index=0, score=0.9005254507064819, display_name=None, category_name=None)], keypoints=[NormalizedKeypoint(x=0.39483290910720825, y=0.4315767288208008, label=None, score=0.0), NormalizedKeypoint(x=0.5157801508903503, y=0.41915029287338257, label=None, score=0.0), NormalizedKeypoint(x=0.45908981561660767, y=0.5378966331481934, label=None, score=0.0), NormalizedKeypoint(x=0.4629867374897003, y=0.6135097146034241, label=None, score=0.0), NormalizedKeypoint(x=0.33285799622535706, y=0.45647960901260376, label=None, score=0.0), NormalizedKeypoint(x=0.5880929231643677, y=0.43357813358306885, label=None, score=0.0)])])

            cv.imshow("Web cam", open_cv_frame)

            if cv.waitKey(1) & 0xFF == ord("q"):
                print("Program stopped by user")
                break

        cap.release()
        cv.destroyAllWindows()


if __name__ == "__main__":
    main()
