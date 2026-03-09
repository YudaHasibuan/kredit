from flask import Flask, render_template, request, redirect, url_for, flash
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from flask_bcrypt import Bcrypt

import pandas as pd
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix

import os
from werkzeug.utils import secure_filename

# ======================
# INIT APP
# ======================

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

app.config["SECRET_KEY"] = "supersecret"
app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///credit.db"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

db = SQLAlchemy(app)
login_manager = LoginManager(app)
login_manager.login_view = "login"
bcrypt = Bcrypt(app)

# ======================
# LOAD DATASET TRAINING
# ======================

dataset = pd.read_csv("dataset_kredit_300.csv")

X_train = dataset[["umur", "penghasilan", "lama_kredit"]]

y_train = dataset["status_kredit"].map({
    "Layak": 1,
    "Tidak Layak": 0
})

model = GaussianNB()
model.fit(X_train, y_train)

# ======================
# MODELS DATABASE
# ======================

class User(db.Model, UserMixin):

    id = db.Column(db.Integer, primary_key=True)

    username = db.Column(db.String(100), unique=True)

    password = db.Column(db.String(255))

    role = db.Column(db.String(50))

    pengajuan = db.relationship("Pengajuan", backref="pemilik", lazy=True)


# ======================
# MODEL KENDARAAN
# ======================

class Kendaraan(db.Model):

    id = db.Column(db.Integer, primary_key=True)

    merk = db.Column(db.String(100))

    nama_motor = db.Column(db.String(100))

    harga = db.Column(db.Float)

    gambar = db.Column(db.String(200))


# ======================
# MODEL PENGAJUAN
# ======================

class Pengajuan(db.Model):

    id = db.Column(db.Integer, primary_key=True)

    user_id = db.Column(db.Integer, db.ForeignKey("user.id"))

    kendaraan_id = db.Column(db.Integer, db.ForeignKey("kendaraan.id"))

    kendaraan = db.relationship("Kendaraan")

    umur = db.Column(db.Integer)

    penghasilan = db.Column(db.Float)

    lama_kredit = db.Column(db.Integer)

    status_kredit = db.Column(db.String(50))

    latitude = db.Column(db.Float)

    longitude = db.Column(db.Float)


@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# ======================
# INIT DATABASE
# ======================

with app.app_context():

    db.create_all()

    if not User.query.filter_by(username="admin").first():

        password = bcrypt.generate_password_hash("admin").decode("utf-8")

        admin = User(
            username="admin",
            password=password,
            role="admin"
        )

        db.session.add(admin)
        db.session.commit()

# ======================
# PREDICTION NAIVE BAYES
# ======================

def predict_kredit(umur, penghasilan, lama_kredit):

    data = [[umur, penghasilan, lama_kredit]]

    pred = model.predict(data)

    return "Layak" if pred[0] == 1 else "Tidak Layak"

# ======================
# LOGIN
# ======================

@app.route("/", methods=["GET", "POST"])
def login():

    if request.method == "POST":

        user = User.query.filter_by(username=request.form["username"]).first()

        if user and bcrypt.check_password_hash(user.password, request.form["password"]):

            login_user(user)

            if user.role == "admin":
                return redirect(url_for("dashboard_admin"))

            return redirect(url_for("dashboard_user"))

        flash("Login gagal")

    return render_template("login.html")

# ======================
# REGISTER
# ======================
@app.route("/register", methods=["GET", "POST"])
def register():

    if request.method == "POST":

        username = request.form.get("username")
        password = request.form.get("password")

        if not username or not password:
            flash("Username dan password wajib diisi")
            return redirect(url_for("register"))

        hashed = bcrypt.generate_password_hash(password).decode("utf-8")

        user = User(
            username=username,
            password=hashed,
            role="user"
        )

        db.session.add(user)
        db.session.commit()

        return redirect(url_for("login"))

    return render_template("register.html")

# ======================
# LOGOUT
# ======================

@app.route("/logout")
@login_required
def logout():

    logout_user()

    return redirect(url_for("login"))

# ======================
# DASHBOARD ADMIN
# ======================

@app.route("/admin/dashboard")
@login_required
def dashboard_admin():

    if current_user.role != "admin":
        return redirect(url_for("dashboard_user"))

    data = Pengajuan.query.all()

    total = len(data)

    layak = len([d for d in data if d.status_kredit == "Layak"])

    tidak = len([d for d in data if d.status_kredit == "Tidak Layak"])

    return render_template(
        "admin_dashboard.html",
        data=data,
        total=total,
        layak=layak,
        tidak=tidak
    )

# ======================
# ADMIN KENDARAAN
# ======================

@app.route("/admin/kendaraan")
@login_required
def kendaraan_admin():

    if current_user.role != "admin":
        return redirect(url_for("dashboard_user"))

    data = Kendaraan.query.all()

    return render_template("admin_kendaraan.html", data=data)

# ======================
# TAMBAH KENDARAAN
# ======================

@app.route("/admin/kendaraan/tambah", methods=["GET","POST"])
@login_required
def tambah_kendaraan():

    if current_user.role != "admin":
        return redirect(url_for("dashboard_user"))

    if request.method == "POST":

        merk = request.form["merk"]
        nama_motor = request.form["nama_motor"]
        harga = float(request.form["harga"])

        file = request.files["gambar"]

        filename = None

        if file and file.filename != "":
            filename = secure_filename(file.filename)
            file.save(os.path.join(app.config["UPLOAD_FOLDER"], filename))

        motor = Kendaraan(
            merk=merk,
            nama_motor=nama_motor,
            harga=harga,
            gambar=filename
        )

        db.session.add(motor)
        db.session.commit()

        return redirect(url_for("kendaraan_admin"))

    return render_template("tambah_kendaraan.html")
@app.route("/admin/kendaraan/hapus/<int:id>")
@login_required
def hapus_kendaraan(id):

    if current_user.role != "admin":
        return redirect(url_for("dashboard_user"))

    motor = Kendaraan.query.get_or_404(id)

    db.session.delete(motor)
    db.session.commit()

    return redirect(url_for("kendaraan_admin"))

# ======================
# LIST MOTOR USER
# ======================

@app.route("/motor")
@login_required
def list_motor():

    data = Kendaraan.query.all()

    return render_template("motor_list.html", data=data)

# ======================
# DASHBOARD USER
# ======================

@app.route("/user/dashboard")
@login_required
def dashboard_user():

    if current_user.role == "admin":
        return redirect(url_for("dashboard_admin"))

    data = Pengajuan.query.filter_by(user_id=current_user.id).all()

    return render_template("user_dashboard.html", data=data)

# ======================
# PENGAJUAN KREDIT
# ======================

@app.route("/user/pengajuan/<int:kendaraan_id>", methods=["GET", "POST"])
@login_required
def pengajuan(kendaraan_id):

    kendaraan = Kendaraan.query.get_or_404(kendaraan_id)

    if request.method == "POST":

        umur = int(request.form["umur"])

        penghasilan = float(request.form["penghasilan"])

        lama_kredit = int(request.form["lama_kredit"])

        hasil = predict_kredit(umur, penghasilan, lama_kredit)

        p = Pengajuan(

            user_id=current_user.id,

            kendaraan_id=kendaraan_id,

            umur=umur,

            penghasilan=penghasilan,

            lama_kredit=lama_kredit,

            status_kredit=hasil,

            latitude=float(request.form["latitude"]) if request.form["latitude"] else None,

            longitude=float(request.form["longitude"]) if request.form["longitude"] else None
        )

        db.session.add(p)

        db.session.commit()

        return redirect(url_for("dashboard_user"))

    return render_template("pengajuan.html", kendaraan=kendaraan)

# ======================
# ANALISIS MODEL
# ======================

@app.route("/analisis")
@login_required
def analisis():

    y_pred = model.predict(X_train)

    acc = accuracy_score(y_train, y_pred)

    precision = precision_score(y_train, y_pred)

    recall = recall_score(y_train, y_pred)

    cm = confusion_matrix(y_train, y_pred)

    return render_template(
        "analisis.html",
        accuracy=round(acc * 100, 2),
        precision=round(precision, 2),
        recall=round(recall, 2),
        cm=cm
    )

# ======================

if __name__ == "__main__":
    app.run(debug=True)