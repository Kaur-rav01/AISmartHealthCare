from flask import Flask, render_template, request,jsonify,redirect,url_for,session
import csv
from datetime import datetime
import os
from groq import Groq
import numpy as np
import pickle
import pandas as pd
from PIL import Image
from werkzeug.utils import secure_filename
import tensorflow as tf


app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

app.secret_key="ravjot234"



chest_model = tf.keras.models.load_model(r'C:\Users\DELL\OneDrive\Desktop\internship_\flask_disease\models\best_model.h5')

scaler= pickle.load(open(r'C:\Users\DELL\OneDrive\Desktop\internship_\flask_disease\models\heart_scaler.pkl', 'rb'))
heart_model=pickle.load(open(r'C:\Users\DELL\OneDrive\Desktop\internship_\flask_disease\models\heart_model.pkl','rb'))
diabetes_model = pickle.load(open(r'C:\Users\DELL\OneDrive\Desktop\internship_\flask_disease\models\diabetes_model.pkl', 'rb'))


os.environ["GROQ_API_KEY"]="REMOVED"
client=Groq(api_key=os.environ["GROQ_API_KEY"])

CSV_FILE="reminders.csv"

if not os.path.exists(CSV_FILE):
    with open(CSV_FILE,"w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=["user","task","datetime"])
        writer.writeheader()
        
REPORTS_FILE = "reports.csv"

# Agar file pehli baar ban rahi hai toh header likho
if not os.path.exists(REPORTS_FILE):
    with open(REPORTS_FILE, "w", newline="",encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["user","report_type","prediction","recommendation","datetime"])
        writer.writeheader()

@app.route("/reports")
def view_reports():
    if not check_patient():
        return redirect(url_for("index"))

    user_reports = []
    with open(REPORTS_FILE,"r",encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["user"] == session["patient_name"]:
                user_reports.append(row)

    return render_template("reports.html", reports=user_reports)

      
@app.route("/save_patient", methods=["POST"])
def save_patient():
    name = request.form.get("name")
    age = request.form.get("age")

    if name and age:
        session["patient_name"] = name
        session["patient_age"] = age
        return redirect(url_for("index"))  # wapas index page
    else:
        return "Please enter name and age", 400

@app.route('/', methods=['GET','POST'])
def index():
    if request.method == 'POST':
        name = request.form.get("name")
        age = request.form.get("age")
        if not name or not age:
            return render_template("index.html", error="Please enter your Name and Age")
        
      
        session["patient_name"] = name
        session["patient_age"] = age
        return redirect(url_for("index"))
    
    return render_template('index.html')



def check_patient():
    if "patient_name" not in session or "patient_age" not in session:
        return False
    return True

 
@app.route('/chest', methods=['GET', 'POST'])
def chest():
    if not check_patient():
        return redirect(url_for("index"))
    
    prediction = None
    image_path = None
    recommendation=None
    if request.method == 'POST':
        file = request.files['image']
        if file and file.filename.strip()!="":
            
            filename = secure_filename(file.filename)
            image_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(image_path)

            img = Image.open(image_path)
            img = img.resize((224, 224))
            img=img.convert("RGB")
            img_array = (np.array(img)) / 255.0
            img_array = np.expand_dims(img_array,axis=0)

            result = chest_model.predict(img_array)[0][0]
            if result>0.5:
                prediction="Higher Chances of Pneumonia"
                
                recommendation="""
                <h5><strong>✅ Recommended Actions:</strong></h5>
                <ul>
                <li>Consult a doctor for further tests </li>
                <li>Rest at home </li>
                <li>Avoid Dust and cold things </li>
                </ul>
                """
            
            else:
                prediction="No Pneumonia Detected"
                
                recommendation="""
                <h5><strong>✅  Healthy Tips:</strong></h5>
                <ul>
                <li>Practice Deep Breathing Exercise </li>
                <li>Avoid Smoking or Secondhand Smoke </li>
                <li>Rest & Recover Properly from Colds/Flu </li>
                </ul>"""
                
            with open("reports.csv", "a", newline="",encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=["user", "report_type", "prediction", "recommendation", "datetime"])
                if f.tell() == 0:  # agar file khali hai toh header likho
                    writer.writeheader()
                writer.writerow({
                    "user": session["patient_name"],                        "report_type": "Chest",
                    "prediction": prediction,
                    "recommendation": recommendation,
                    "datetime": datetime.now().strftime("%Y-%m-%d %H:%M")
            })

            return render_template('chest.html', prediction=prediction, image_path=filename, recommendation=recommendation)
        return render_template('chest.html')
    return render_template('chest.html')    

@app.route('/heart', methods=['GET', 'POST'])
def heart():
    
    if not check_patient():
        return redirect(url_for("index"))
    
    
    prediction = None
    recommendation=None
    if request.method == 'POST':
        age=int(request.form['age'])
        gender=1 if request.form['gender']=='Male' else 0
        cp=int(request.form['cp'])
        trestbps=int(request.form['trestbps'])
        chol=int(request.form['chol'])
        fbs=int(request.form['fbs'])
        restecg=int(request.form['restecg'])
        thalach=int(request.form['thalach'])
        exang=int(request.form['exang'])
        oldpeak=float(request.form['oldpeak'])
        slope=int(request.form['slope'])
        ca=int(request.form['ca'])
        thal=int(request.form['thal'])
        
        
        features = np.array([[age,gender,cp,trestbps,chol,fbs,restecg,thalach,exang,oldpeak,slope,ca,thal]])
        scaled_features=scaler.transform(features)
        result = heart_model.predict(scaled_features)[0]
        if result==1:
            prediction="Higher Chances of Heart Disease"
            
            recommendation="""
            <h5><strong>✅ Recommended Actions:</strong></h5>
            <ul>
            <li>Consult a cardiologist immediately </li>
            <li>Control cholesterol and blood pressure </li>
            <li>Follow a heart healthy diet </li>
            </ul>
            """
        else:
            prediction="Low Chances of Heart Disease"
            recommendation="""
            <h5><strong>✅ Recommended Actions:</strong></h5>
            <ul>
            <li>Keep up the good lifestyle! </li>
            <li>Exercise regularly</li>
            <li>MMonitor BP and sugar levels</li>
            </ul>
            """
            
        with open("reports.csv", "a", newline="",encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["user", "report_type", "prediction", "recommendation", "datetime"])
            if f.tell() == 0:  # agar file khali hai toh header likho
                writer.writeheader()
            writer.writerow({
                "user": session["patient_name"],                    "report_type": "Heart",
                "prediction": prediction,
                "recommendation": recommendation,
                "datetime": datetime.now().strftime("%Y-%m-%d %H:%M")
            })
                
                
    return render_template('heart.html', prediction=prediction , recommendation=recommendation)


@app.route('/reports')
def reports():
    if not check_patient():
        return redirect(url_for("index"))

    reports_data = []
    with open("reports.csv", "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["name"] == session["patient_name"]:  # filter by current patient
                reports_data.append(row)

    return render_template("report.html", reports=reports_data, active_page="reports")

@app.route('/diabetes', methods=['GET', 'POST'])
def diabetes():
    
    if not check_patient():
        return redirect(url_for("index"))
    
    
    prediction = None
    recommendation=None
    
    if request.method == 'POST':
        age=int(request.form['age'])
        gender=1 if request.form['gender']=='Male' else 0
        
        yes_no_fields=[
            'urination','thirst','weight_loss','hunger','fungal_infection','hair_loss',
            'irritability','slow_healing','muscle_weakness','obesity',
            'stiff_muscles','vision','itching','weakness'
        ]
        
        inputs=[age,gender]
        for field in yes_no_fields:
            inputs.append(1 if request.form[field]=='Yes' else 0)
            
        features=np.array([inputs])
        result=diabetes_model.predict(features)[0]
        
        if result==1:
            prediction="Diabetic"
            
            recommendation="""
            <h5><strong>✅ Recommended Actions:</strong></h5>
            <ul>
            <li>Maintain a balanced, low-sugar diet </li>
            <li>Exercise regularly (30 mins/day) </li>
            <li>Monitor your blood sugar levels regularly </li>
            <li>Take medications as prescribed </li>
            <li>Get regular checkups </li>
            </ul>
            """
        else:
            prediction="Not Diabetic"
            recommendation="""
            <h5><strong>✅ Recommended Actions:</strong></h5>
            <ul>
            <li>Keep up the good lifestyle! </li>
            <li>Eat healthy and stay active.</li>
            <li>Monitor blood sugar yearly.</li>
            </ul>
            """
            
        with open("reports.csv", "a", newline="",encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=["user", "report_type", "prediction", "recommendation", "datetime"])
                if f.tell() == 0:  # agar file khali hai toh header likho
                    writer.writeheader()
                writer.writerow({
                    "user": session["patient_name"],
                    "report_type": "Diabetes",
                    "prediction": prediction,
                    "recommendation": recommendation,
                    "datetime": datetime.now().strftime("%Y-%m-%d %H:%M")
                })
    return render_template('diabetes.html', prediction=prediction,recommendation=recommendation)


@app.route('/chatbot',methods=['GET','POST'])
def chatbot():
    
    if not check_patient():
        return redirect(url_for("index"))
    
    
    if request.method=="POST":
        try:
            user_input=request.json.get("message","Hello")
            
            res=client.chat.completions.create(
                model="llama3-8b-8192",
                messages=[
                    {"role":"system","content":"You area a friendly medical-related chatbot."},
                    {"role":"user","content":user_input}
                ],
                temperature=0.7,
                max_tokens=300
            )
            reply=res.choices[0].message.content 
            return jsonify({"reply":reply})
        
        except Exception as e:
            print("Error:" ,e)
            
            return jsonify({"reply":f"Server Error: {str(e)}"}),500
       
    return render_template('chatbot.html')

@app.route('/reminder')
def reminders_page():
    
    if not check_patient():
        return redirect(url_for("index"))
    
    return render_template("reminder.html")

@app.route("/add_reminder",methods=["POST"])
def add_reminder():
    user=request.form.get("user") or session.get("patient_name", "Unknown")
    task=request.form.get("task")
    date=request.form.get("date")
    time_=request.form.get("time")
    dt=f"{date} {time_}"
    
    with open(CSV_FILE,"a",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=["user","task","datetime"])
        writer.writerow({"user":user,"task":task,"datetime":dt})
        
    return jsonify({"status":"success"})

@app.route("/check_reminder")
def check_reminders():
    if "patient_name" not in session:
        return jsonify([])
    now=datetime.now()
    due_tasks=[]
    
    with open(CSV_FILE) as f:
        reader=csv.DictReader(f)
        for row in reader:
            try:
                
                if "user" not in row or "datetime" not in row:
                    continue  
                reminder_time=datetime.strptime(row["datetime"],"%Y-%m-%d %H:%M")
                if  row["user"] == session["patient_name"] and reminder_time<=now:
                    due_tasks.append(row["task"])
            except ValueError:
                pass
    return jsonify(due_tasks)

if __name__ == '__main__':
    app.run(debug=True)
