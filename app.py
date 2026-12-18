from flask import Flask, render_template, Response, jsonify
import camera   # import the module, not variables — so we always get live data

app = Flask(__name__)


@app.route("/")
def main():
    return render_template("index.html")


def generate_frames():
    """Yield MJPEG frames from the background detection thread."""
    while True:
        jpeg = camera.get_jpeg()
        if jpeg:
            yield (
                b'--frame\r\n'
                b'Content-Type: image/jpeg\r\n\r\n' + jpeg + b'\r\n\r\n'
            )


@app.route('/video_feed')
def video_feed():
    return Response(
        generate_frames(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )


@app.route('/detections')
def detections():
    """Return current frame detections as JSON."""
    return jsonify(camera.get_detections())


@app.route('/alerts')
def alerts():
    """Return dangerous animal alert state as JSON."""
    return jsonify(camera.get_alerts())


if __name__ == '__main__':
    # threaded=True lets Flask handle /video_feed and /detections concurrently
    app.run(host='127.0.0.1', port=5000, threaded=True, debug=False)
