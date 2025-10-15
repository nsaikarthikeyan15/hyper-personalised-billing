
from flask import Flask, render_template, request, redirect, url_for, flash, jsonify, send_file
import os
from werkzeug.utils import secure_filename

# Try to import the billing module; if it's missing at runtime the app will still start
# but recognition/register features will return informative errors.
try:
    import billing_face_system as bfs
    HAS_BFS = True
except Exception as e:
    bfs = None
    HAS_BFS = False
    _import_error = str(e)

DB_FILE = "billing_system.db"
UPLOAD_FOLDER = "uploads"
ALLOWED_EXT = {"png", "jpg", "jpeg"}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "devsecret")
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        name = request.form.get("name","").strip()
        phone = request.form.get("phone","").strip()
        email = request.form.get("email","").strip()
        location = request.form.get("location","").strip()
        file = request.files.get("image")
        if not (name and phone and email and file):
            flash("Please fill required fields and upload an image", "error")
            return redirect(request.url)
        filename = secure_filename(file.filename)
        ext = filename.rsplit(".",1)[-1].lower()
        if ext not in ALLOWED_EXT:
            flash("Unsupported image type", "error")
            return redirect(request.url)
        saved_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.save(saved_path)
        if not HAS_BFS:
            flash(f"Registration saved locally but billing backend not available: {_import_error}", "warning")
            return redirect(url_for("index"))
        try:
            bfs.register_customer(name, phone, email, saved_path, location)
            flash("Customer registered", "success")
            return redirect(url_for("customers"))
        except Exception as e:
            flash(f"Registration failed: {e}", "error")
            return redirect(request.url)
    return render_template("register.html")

@app.route("/customers")
def customers():
    if not HAS_BFS:
        flash(f"Backend not available: {_import_error}", "warning")
        return render_template("customers.html", customers=[])
    try:
        customers = bfs.list_customers()
    except Exception as e:
        flash(f"Could not load customers: {e}", "error")
        customers = []
    return render_template("customers.html", customers=customers)

@app.route("/recognize", methods=["GET","POST"])
def recognize():
    # GET shows a page with upload form
    if request.method == "GET":
        return render_template("recognize.html")
    file = request.files.get("image")
    if not file:
        flash("Please upload an image", "error")
        return redirect(request.url)
    filename = secure_filename(file.filename)
    saved_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(saved_path)
    if not HAS_BFS:
        flash(f"Recognition not available: {_import_error}", "warning")
        return redirect(url_for("index"))
    try:
        # Attempt to use internal helper to find best match.
        # billing_face_system exposes functions to load customer data and match encodings.
        # We'll compute encoding here and use BFS helpers if available.
        import face_recognition
        img = face_recognition.load_image_file(saved_path)
        encs = face_recognition.face_encodings(img)
        if not encs:
            flash("No face found in the uploaded image", "error")
            return redirect(request.url)
        face_encoding = encs[0]
        # load customer data from bfs (expects list of tuples (id, name, enc, points, ...))
        customer_data = bfs._load_all_customers_for_matching() if hasattr(bfs, "_load_all_customers_for_matching") else None
        if customer_data is None:
            # try using list_customers and reconstruct minimal customer_data
            customers = bfs.list_customers()
            # customers might be list of dicts or tuples
            customer_data = []
            for c in customers:
                # adapt to possible shapes
                if isinstance(c, dict):
                    customer_data.append((c.get("id"), c.get("name"), c.get("face_encoding"), c.get("points",0)))
                else:
                    # assume tuple (id,name,enc,...)
                    customer_data.append(c)
        match = bfs._find_best_customer_match(face_encoding, customer_data)
        if match and match[0]:
            cid, name, score = match[0], match[1], match[2] if len(match)>2 else None
            flash(f"Recognized customer: {name} (id: {cid})", "success")
            return redirect(url_for("customers"))
        else:
            flash("No matching customer found", "info")
            return redirect(url_for("register"))
    except Exception as e:
        flash(f"Recognition failed: {e}", "error")
        return redirect(request.url)

if __name__ == "__main__":
    # Initialize DB if billing backend available
    if HAS_BFS and not os.path.exists(DB_FILE):
        try:
            bfs.init_db()
            print("Database initialized.")
        except Exception as e:
            print("Could not initialize DB:", e)
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT",5000)), debug=True)
