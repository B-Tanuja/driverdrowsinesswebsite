from flask import Flask, render_template, jsonify
import threading
import detector

app = Flask(__name__)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/start')
def start():
    if not detector.is_running:
        t = threading.Thread(target=detector.start_detection)
        t.daemon = True
        t.start()
    return jsonify({"status": "started"})

@app.route('/stop')
def stop():
    detector.stop_detection()
    return jsonify({"status": "stopped"})

@app.route('/status')
def status():
    return jsonify(detector.get_status())

@app.route('/alert')
def alert():
    pygame.mixer.music.play()
    return jsonify({"alert": "triggered"})

if __name__ == '__main__':
    app.run(debug=True)
