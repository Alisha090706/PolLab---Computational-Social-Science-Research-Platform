# app.py
from flask import Flask
from config import Config
from models import db
from routes import main


def create_app():
    app = Flask(__name__)
    app.config.from_object(Config)
    db.init_app(app)

    # Main participant-facing routes
    app.register_blueprint(main)

    # Researcher platform routes (all under /researcher/)
    from researcher_routes import researcher
    app.register_blueprint(researcher, url_prefix='/researcher')

    with app.app_context():
        db.create_all()
    return app


if __name__ == '__main__':
    app = create_app()
    print("\nPolLab running at http://localhost:5000")
    print("Researcher portal: http://localhost:5000/researcher/login")
    print(f"Researcher key: {Config.RESEARCHER_KEY}")
    print(f"Database: instance/pollab.db (studies are kept separate via study_config_id)\n")
    # use_reloader=False is required here: the reloader restarts the whole
    # process (and kills any in-flight background threads, like a running
    # simulation) whenever it *thinks* a watched file changed - including
    # stdlib/site-packages files it wasn't meant to care about. Since
    # simulations run in a background thread (see researcher_routes.py),
    # a reload mid-run silently kills the job while the DB still shows
    # status='running' forever.
    app.run(debug=True, port=5000, use_reloader=False)
