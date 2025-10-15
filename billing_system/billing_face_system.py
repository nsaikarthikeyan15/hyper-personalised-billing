#!/usr/bin/env python3
"""
billing_face_system.py

Billing + customer database with improved face recognition and loyalty stars.
SQLite used for persistence (billing_system.db)

Changes requested:
- Stars loop (reset) after reaching 5.
- If a purchase causes a customer to reach 5 stars, a 50% discount is applied automatically to that purchase.
- Face recognition matching improved by using face distances and a tighter tolerance.
- Database stores a 'location' field for each customer (and tries to migrate if the column is missing).
- Main logic remains the same as the original, but with the requested improvements.
"""

import argparse
import sqlite3
import pickle
from datetime import datetime
import numpy as np
import face_recognition
import cv2
import os
import sys

DB_FILE = "billing_system.db"
HAAR_FILE = "haarcascade_frontalface_default.xml"
# A slightly stricter tolerance for more accurate matches (lower -> stricter)
FACE_MATCH_TOLERANCE = 0.45
# Max % discount from redeeming stars (cap)
MAX_REDEEM_PERCENT = 0.50

# ----------------- Database Initialization / Migration -----------------
def init_db():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()

    # Create customers table including location and points
    c.execute("""
    CREATE TABLE IF NOT EXISTS customers (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT,
        phone TEXT,
        email TEXT,
        face_encoding BLOB,
        points INTEGER DEFAULT 0,
        location TEXT DEFAULT ''
    )
    """)

    # Create bills table
    c.execute("""
    CREATE TABLE IF NOT EXISTS bills (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        customer_id INTEGER,
        product_name TEXT,
        amount REAL,
        date TEXT,
        FOREIGN KEY (customer_id) REFERENCES customers(id)
    )
    """)

    # If older DB existed without 'location' column, attempt to add it (safe)
    try:
        c.execute("ALTER TABLE customers ADD COLUMN location TEXT DEFAULT ''")
    except sqlite3.OperationalError:
        # column already exists or cannot be added; ignore
        pass

    conn.commit()
    conn.close()
    print("✅ Database initialized / migrated! (billing_system.db)")

# ----------------- Register Customer -----------------
def register_customer(name, phone, email, image_path, location=""):
    if not os.path.exists(image_path):
        print(f"⚠️ Image not found: {image_path}")
        return

    image = face_recognition.load_image_file(image_path)
    encodings = face_recognition.face_encodings(image)

    if len(encodings) == 0:
        print("⚠️ No face detected in the image. Registration failed.")
        return

    encoding = encodings[0]

    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute(
        "INSERT INTO customers (name, phone, email, face_encoding, points, location) VALUES (?, ?, ?, ?, ?, ?)",
        (name, phone, email, pickle.dumps(encoding), 0, location)
    )
    conn.commit()
    conn.close()
    print(f"✅ Registered {name} successfully! (Location: {location})")

# ----------------- Improve recognition: choose best match by distance -----------------
def _find_best_customer_match(face_encoding, customer_data, tolerance=FACE_MATCH_TOLERANCE):
    """
    customer_data: list of tuples (id, name, encoding, points)
    returns (best_customer_id, best_name, best_points, best_distance) or (None, None, None, None)
    """
    best_id = None
    best_name = None
    best_points = None
    best_distance = None

    # Build array of known encodings
    known_encodings = []
    ids = []
    names = []
    points = []
    for cid, cname, enc, pts in customer_data:
        try:
            known_encodings.append(enc)
            ids.append(cid)
            names.append(cname)
            points.append(pts)
        except Exception:
            continue

    if not known_encodings:
        return None, None, None, None

    distances = face_recognition.face_distance(known_encodings, face_encoding)  # returns array
    min_idx = int(np.argmin(distances))
    min_distance = float(distances[min_idx])

    if min_distance <= tolerance:
        best_id = ids[min_idx]
        best_name = names[min_idx]
        best_points = points[min_idx]
        best_distance = min_distance
        return best_id, best_name, best_points, best_distance

    return None, None, None, None

# ----------------- Recognize Customer via Webcam -----------------
def recognize_customer_webcam(timeout_seconds=30):
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()

    c.execute("SELECT id, name, face_encoding, points FROM customers")
    rows = c.fetchall()
    customer_data = []
    for row in rows:
        try:
            enc = pickle.loads(row[2])
        except Exception:
            continue
        customer_data.append((row[0], row[1], enc, row[3]))

    if not customer_data:
        print("⚠️ No customers in database!")
        conn.close()
        return None

    video_capture = cv2.VideoCapture(0)
    if not video_capture.isOpened():
        print("⚠️ Unable to open webcam.")
        conn.close()
        return None

    haar_cascade = cv2.CascadeClassifier(HAAR_FILE)
    if haar_cascade.empty():
        print(f"⚠️ Haar cascade file not found or invalid: {HAAR_FILE}")
        video_capture.release()
        conn.close()
        return None

    print("🔎 Looking for faces... Press 'q' to quit.")
    recognized_id = None
    start_time = datetime.now()

    try:
        while True:
            ret, frame = video_capture.read()
            if not ret:
                continue

            # timeout safety
            if (datetime.now() - start_time).total_seconds() > timeout_seconds:
                print("⏱️ Recognition timeout.")
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = haar_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb_frame = np.ascontiguousarray(rgb_frame)

            # For each detected face, compute encoding and find best match via distance
            for (x, y, w, h) in faces:
                # face_recognition expects box in (top, right, bottom, left)
                top, right, bottom, left = y, x + w, y + h, x
                encs = face_recognition.face_encodings(rgb_frame, [(top, right, bottom, left)])
                if len(encs) == 0:
                    continue
                face_encoding = encs[0]

                # Find best match among known encodings
                best_id, best_name, best_points, best_distance = _find_best_customer_match(face_encoding, customer_data)
                if best_id is not None:
                    recognized_id = best_id
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    cv2.putText(frame, f"{best_name} ({best_distance:.2f})", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
                    print(f"✅ Recognized {best_name} (distance {best_distance:.3f})!")
                    show_customer_profile(recognized_id)
                    video_capture.release()
                    cv2.destroyAllWindows()
                    conn.close()
                    return recognized_id

            cv2.imshow('Face Recognition', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        video_capture.release()
        cv2.destroyAllWindows()
        conn.close()

    return None

# ----------------- Show Customer Profile -----------------
def show_customer_profile(customer_id):
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("SELECT name, phone, email, points, location FROM customers WHERE id = ?", (customer_id,))
    customer = c.fetchone()
    conn.close()

    if customer:
        print("----- Customer Profile -----")
        print(f"Name    : {customer[0]}")
        print(f"Phone   : {customer[1]}")
        print(f"Email   : {customer[2]}")
        print(f"Location: {customer[4]}")
        print(f"Stars   : {'⭐' * customer[3]} ({customer[3]}/5)")
        print("----------------------------")

# ----------------- Create Bill -----------------
def create_bill(customer_id, product_name, amount):
    date = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute(
        "INSERT INTO bills (customer_id, product_name, amount, date) VALUES (?, ?, ?, ?)",
        (customer_id, product_name, amount, date)
    )
    conn.commit()
    conn.close()
    print(f"✅ Bill created: {product_name} - ₹{amount:.2f}")

# ----------------- List Customers -----------------
def list_customers():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    for row in c.execute("SELECT id, name, phone, email, points, location FROM customers"):
        print(row)
    conn.close()

# ----------------- List Bills -----------------
def list_bills():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    for row in c.execute("SELECT id, customer_id, product_name, amount, date FROM bills"):
        print(row)
    conn.close()

# ----------------- Delete Customer -----------------
def delete_customer(customer_id):
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("DELETE FROM bills WHERE customer_id = ?", (customer_id,))
    c.execute("DELETE FROM customers WHERE id = ?", (customer_id,))
    conn.commit()
    conn.close()
    print(f"🗑️ Customer ID {customer_id} and their bills deleted successfully!")

# ----------------- Smart Checkout with Star System (improved) -----------------
def smart_checkout():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()

    c.execute("SELECT id, name FROM customers")
    customers = c.fetchall()

    if not customers:
        print("⚠️ No customers registered yet. Please register first!")
        conn.close()
        return

    print("👤 Ready for recognition. Look at the camera...")
    customer_id = recognize_customer_webcam()

    if customer_id:
        products = []
        total = 0.0
        while True:
            product_name = input("Enter product name (or 'done' to finish): ").strip()
            if product_name.lower() == "done":
                break
            try:
                amount = float(input(f"Enter amount for {product_name}: ₹"))
            except ValueError:
                print("⚠️ Invalid amount. Try again.")
                continue

            create_bill(customer_id, product_name, amount)
            products.append((product_name, amount))
            total += amount

        if not products:
            print("❌ No products purchased. Stars not updated.")
            conn.close()
            return

        # Fetch current stars
        c.execute("SELECT points FROM customers WHERE id = ?", (customer_id,))
        row = c.fetchone()
        current_stars = int(row[0]) if row else 0
        discount = 0.0

        print(f"\n⭐ You currently have {current_stars} star(s).")

        # Option: Redeem existing stars for discount
        if current_stars > 0:
            redeem_choice = input("Do you want to redeem your stars for discount? (yes/no): ").strip().lower()
            if redeem_choice == "yes":
                # 10% per star, capped at MAX_REDEEM_PERCENT (50%)
                discount_rate = min(current_stars * 0.10, MAX_REDEEM_PERCENT)
                discount = total * discount_rate
                total -= discount
                print(f"✅ Redeemed {current_stars} star(s) for {discount_rate*100:.0f}% discount (-₹{discount:.2f})!")
                current_stars = 0  # redeemed

        # After this purchase, the customer *earns* 1 star
        new_stars = current_stars + 1

        # If reaching or exceeding 5 stars, apply automatic 50% discount to the current (remaining) total
        if new_stars >= 5:
            extra_discount = total * 0.50
            total -= extra_discount
            print(f"\n🎉 Loyalty Milestone! Reached 5 stars — 50% automatic discount applied (-₹{extra_discount:.2f}).")
            new_stars = 0  # loop/reset after awarding

        # Update points in DB
        c.execute("UPDATE customers SET points = ? WHERE id = ?", (new_stars, customer_id))
        conn.commit()

        # Print receipt
        print("\n----- Mini Receipt -----")
        for name, amt in products:
            print(f"{name}: ₹{amt:.2f}")
        if discount > 0:
            print(f"Stars Redeem Discount : -₹{discount:.2f}")
        # Note: extra_discount already included in total changes; show total directly
        print(f"Final Total: ₹{total:.2f}")
        print(f"Stars Balance: {'⭐' * new_stars} ({new_stars}/5)")
        print("------------------------")
    else:
        print("❌ No customer recognized. Checkout cancelled.")

    conn.close()

# ----------------- Face Detection Demo with Haar Cascade -----------------
def face_detection_demo():
    trainedDataset = cv2.CascadeClassifier(HAAR_FILE)
    video = cv2.VideoCapture(0)

    if trainedDataset.empty():
        print(f"⚠️ Haar cascade file not found or invalid: {HAAR_FILE}")
        return

    print("📷 Face Detection Demo Running... Press 'q' to quit.")

    while True:
        success, frame = video.read()
        if not success:
            print("⚠️ Video Completed Or Frame Nil")
            break

        gray_image = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = trainedDataset.detectMultiScale(gray_image, scaleFactor=1.1, minNeighbors=5)

        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        cv2.imshow('Face Detection', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    video.release()
    cv2.destroyAllWindows()

# ----------------- CLI Arguments -----------------
def main():
    parser = argparse.ArgumentParser(description="Billing + Face Recognition System (improved)")
    subparsers = parser.add_subparsers(dest="command")

    subparsers.add_parser("init-db")

    reg_parser = subparsers.add_parser("register")
    reg_parser.add_argument("--name", required=True)
    reg_parser.add_argument("--phone", required=True)
    reg_parser.add_argument("--email", required=True)
    reg_parser.add_argument("--image", required=True)
    reg_parser.add_argument("--location", required=False, default="")

    subparsers.add_parser("recognize")
    subparsers.add_parser("checkout")

    bill_parser = subparsers.add_parser("create-bill")
    bill_parser.add_argument("--customer", type=int, required=True)
    bill_parser.add_argument("--product", type=str, required=True)
    bill_parser.add_argument("--amount", type=float, required=True)

    subparsers.add_parser("list-customers")
    subparsers.add_parser("list-bills")

    del_parser = subparsers.add_parser("delete-customer")
    del_parser.add_argument("--id", type=int, required=True)

    subparsers.add_parser("face-detect")

    args = parser.parse_args()

    if args.command == "init-db":
        init_db()
    elif args.command == "register":
        register_customer(args.name, args.phone, args.email, args.image, args.location)
    elif args.command == "recognize":
        recognize_customer_webcam()
    elif args.command == "checkout":
        smart_checkout()
    elif args.command == "create-bill":
        create_bill(args.customer, args.product, args.amount)
    elif args.command == "list-customers":
        list_customers()
    elif args.command == "list-bills":
        list_bills()
    elif args.command == "delete-customer":
        delete_customer(args.id)
    elif args.command == "face-detect":
        face_detection_demo()
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
5
