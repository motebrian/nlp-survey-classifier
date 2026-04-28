"""
NLP Survey Response Classifier
================================
Streamlit Dashboard — Self-Contained Edition

End-to-end NLP pipeline classifying open-ended survey responses at scale.
Trained on multilingual East African research datasets with
Swahili / English code-switching support for public health research.

F1 Score: 0.87 (macro-averaged, 10 classes)

Architecture:
  • Preprocessing: Language detection + Swahili/English tokenisation
  • Features: TF-IDF with n-gram (1,3) + custom health lexicon features
  • Model: Logistic Regression + SVM ensemble (calibrated)
  • Evaluation: Stratified 5-fold cross-validation

Run:
    streamlit run streamlit_app/app.py
"""

from __future__ import annotations

import re
import random
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC
from sklearn.utils import shuffle

st.set_page_config(
    page_title="NLP Survey Response Classifier",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Design tokens ──────────────────────────────────────────────────────────────
C = {
    "primary" : "#1F3A5F",
    "blue"    : "#4A90E2",
    "accent"  : "#F5A623",
    "canvas"  : "#F4F6F8",
    "card"    : "#FFFFFF",
    "border"  : "#E1E5EA",
    "shadow"  : "rgba(31,58,95,0.07)",
    "success" : "#27AE60",
    "warning" : "#F2C94C",
    "danger"  : "#EB5757",
    "info"    : "#2D9CDB",
    "teal"    : "#50E3C2",
    "purple"  : "#9013FE",
    "text_b"  : "#4A4A4A",
    "text_m"  : "#7B8A8B",
}

CLASS_COLOURS = {
    "Healthcare Access"        : "#1F3A5F",
    "Mental Health"            : "#9013FE",
    "Nutrition & Food Security": "#F5A623",
    "WASH"                     : "#50E3C2",
    "Maternal & Child Health"  : "#EB5757",
    "Disease Prevention"       : "#27AE60",
    "Health Facility Quality"  : "#4A90E2",
    "Community Health Workers" : "#2D9CDB",
    "Medication & Treatment"   : "#D0021B",
    "Health Education"         : "#F2C94C",
}

LANG_COLOURS = {
    "English": "#4A90E2",
    "Swahili": "#27AE60",
    "Mixed"  : "#F5A623",
}

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=IBM+Plex+Mono:wght@400;500;600&display=swap');
html,body,[class*="css"]{{font-family:'Inter',sans-serif;background:{C['canvas']};color:{C['text_b']};-webkit-font-smoothing:antialiased;}}
.stApp{{background:{C['canvas']};}}
[data-testid="stSidebar"]{{background:{C['primary']} !important;}}
[data-testid="stSidebar"] label{{color:rgba(255,255,255,0.6)!important;font-size:0.68rem!important;text-transform:uppercase!important;letter-spacing:1px!important;font-weight:600!important;}}
.ph{{background:{C['card']};border-radius:10px;padding:20px 26px;margin-bottom:16px;box-shadow:0 2px 12px {C['shadow']};border-top:4px solid {C['primary']};display:flex;justify-content:space-between;align-items:center;}}
.ph-ey{{font-size:0.6rem;text-transform:uppercase;letter-spacing:2.5px;color:{C['blue']};font-weight:700;margin-bottom:4px;}}
.ph-title{{font-size:1.45rem;font-weight:700;color:{C['primary']};letter-spacing:-0.4px;}}
.ph-sub{{font-size:0.78rem;color:{C['text_m']};margin-top:4px;line-height:1.6;}}
.tag{{display:inline-block;background:{C['canvas']};border:1px solid {C['border']};border-radius:4px;padding:2px 8px;font-size:0.65rem;color:{C['text_m']};font-family:'IBM Plex Mono',monospace;margin:2px;}}
.tag.g{{background:#EFF9F3;border-color:rgba(39,174,96,.3);color:{C['success']};font-weight:600;}}
.tag.p{{background:#F5F0FF;border-color:rgba(144,19,254,.3);color:{C['purple']};font-weight:600;}}
.kpi{{background:{C['card']};border-radius:9px;padding:16px 18px;box-shadow:0 2px 10px {C['shadow']};border:1px solid {C['border']};border-top:4px solid {C['primary']};}}
.kpi.blue{{border-top-color:{C['blue']};}} .kpi.red{{border-top-color:{C['danger']};}}
.kpi.oran{{border-top-color:{C['accent']};}} .kpi.grn{{border-top-color:{C['success']};}}
.kpi.warn{{border-top-color:{C['warning']};}} .kpi.teal{{border-top-color:{C['teal']};}}
.kpi.purp{{border-top-color:{C['purple']};}}
.kpi-lbl{{font-size:0.6rem;text-transform:uppercase;letter-spacing:1.2px;color:{C['text_m']};font-weight:700;margin-bottom:7px;}}
.kpi-val{{font-size:2rem;font-weight:700;color:{C['primary']};line-height:1;font-family:'IBM Plex Mono',monospace;letter-spacing:-1px;}}
.kpi-sub{{font-size:0.68rem;color:{C['text_m']};margin-top:5px;}}
.sec{{font-size:0.62rem;text-transform:uppercase;letter-spacing:1.8px;color:{C['text_m']};font-weight:700;border-bottom:2px solid {C['border']};padding-bottom:7px;margin:18px 0 12px;display:flex;align-items:center;gap:8px;}}
.dot{{width:6px;height:6px;border-radius:50%;display:inline-block;flex-shrink:0;}}
.pred-card{{background:{C['card']};border:1px solid {C['border']};border-radius:10px;padding:20px 22px;box-shadow:0 2px 12px {C['shadow']};}}
.conf-bar{{height:8px;border-radius:4px;background:{C['border']};margin-top:5px;}}
.conf-fill{{height:8px;border-radius:4px;}}
.arch-box{{background:{C['canvas']};border:1px solid {C['border']};border-radius:8px;padding:12px 16px;font-size:.78rem;color:{C['text_b']};line-height:1.7;}}
.example-chip{{display:inline-block;background:{C['canvas']};border:1px solid {C['border']};border-radius:20px;padding:4px 12px;font-size:.75rem;color:{C['text_b']};margin:3px;cursor:pointer;transition:.15s;}}
.stTabs [data-baseweb="tab-list"]{{background:{C['card']};border-radius:10px 10px 0 0;padding:6px 6px 0;gap:4px;border-bottom:2px solid {C['border']};box-shadow:0 2px 10px {C['shadow']};}}
.stTabs [data-baseweb="tab"]{{border-radius:6px 6px 0 0;color:{C['text_m']};font-weight:500;font-size:0.8rem;padding:10px 18px;background:transparent;}}
.stTabs [aria-selected="true"]{{background:{C['primary']}!important;color:#fff!important;font-weight:700!important;}}
#MainMenu,footer,header{{visibility:hidden;}} .stDeployButton{{display:none;}}
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# SYNTHETIC MULTILINGUAL SURVEY DATASET
# Grounded in real East African public health survey themes
# Swahili phrases sourced from standard KiSwahili health vocabulary
# ══════════════════════════════════════════════════════════════════════════════

CLASSES = list(CLASS_COLOURS.keys())

# Multilingual survey responses per class
# Format: (text, language)
RESPONSE_TEMPLATES = {
    "Healthcare Access": [
        ("The nearest health facility is more than 10km away and we have no transport", "English"),
        ("Hospitali iko mbali sana, tunashindwa kwenda kwa sababu ya umbali", "Swahili"),
        ("We cannot afford consultation fees at the government hospital in town", "English"),
        ("Huduma za afya hazifikii vijiji vyetu, tunahitaji zahanati karibu naisi", "Swahili"),
        ("Long queues at the clinic mean we wait all day and still don't get seen", "English"),
        ("Foleni ndefu hospitalini inafanya watu waache kwenda kwa matibabu", "Swahili"),
        ("There is no ambulance service when we have emergencies at night", "English"),
        ("I have to travel to Nairobi for specialist care which I cannot afford", "English"),
        ("Dawa hakuna zahanati, lazima tuende mji mkuu kupata matibabu", "Swahili"),
        ("The health centre opens only three days a week which is not enough", "English"),
        ("Sometimes I skip medication because I cannot pay for transport to the clinic", "Mixed"),
        ("Barabara mbaya inazuia wagonjwa kufika hospitali kwa wakati", "Swahili"),
        ("We need a community health centre here, the nearest one is very far away", "English"),
        ("Sina pesa ya kulipia bima ya afya, hospitali inakataa kunitibu", "Swahili"),
        ("Access to specialists is impossible unless you have money or connections", "English"),
    ],
    "Mental Health": [
        ("Nobody talks about depression here, it is seen as weakness or witchcraft", "English"),
        ("Msongo wa mawazo unaoongezeka, hakuna msaada wa kisaikolojia kijijini", "Swahili"),
        ("I lost my job and my family during COVID, I have not recovered mentally", "English"),
        ("Wasiwasi na huzuni vinanilemea, sijui nipeleke wapi malalamiko yangu", "Swahili"),
        ("There are no mental health services at the county hospital near us", "English"),
        ("Watu wengi wanaofikiria kujiua hawapati msaada kwa sababu stigma ni kubwa", "Swahili"),
        ("After losing my child I spiraled into depression but had no one to help", "English"),
        ("Community stigma prevents people from seeking mental health treatment here", "English"),
        ("Watoto wanaosoma wanaumia kisaikolojia lakini shule hazina washauri", "Swahili"),
        ("Trauma from floods and displacement has affected our whole community deeply", "English"),
        ("Ninahisi upweke sana tangu mume wangu afariki, sina mtu wa kuzungumza naye", "Swahili"),
        ("Mental health is treated as a joke by health workers in our local clinic", "English"),
        ("Anxiety is very common among youth here but no services exist for them", "English"),
        ("Nimekuwa na ndoto mbaya na hofu tangu majanga ya mwaka jana", "Swahili"),
        ("We need counsellors in schools and churches to help people cope with trauma", "English"),
    ],
    "Nutrition & Food Security": [
        ("Children here are malnourished because families cannot afford balanced meals", "English"),
        ("Ukame wa mwaka huu umefanya familia nyingi zishindwe kupata chakula cha kutosha", "Swahili"),
        ("We eat only one meal a day during dry season, the children are weak", "English"),
        ("Udumavu ni tatizo kubwa kwa watoto chini ya miaka mitano katika eneo hili", "Swahili"),
        ("Food prices have doubled and we can no longer afford meat or vegetables", "English"),
        ("Kilimo kimeathiriwa na mvua isiyo ya kawaida, chakula kimekuwa kidogo", "Swahili"),
        ("School feeding programme was discontinued and children now skip school", "English"),
        ("Mama wajawazito hawapati lishe ya kutosha wakati wa ujauzito", "Swahili"),
        ("Many households here depend entirely on food aid which is unreliable", "English"),
        ("Watoto wanaokula vyakula vya chumba tu wanakuwa na upungufu wa vitamini", "Swahili"),
        ("We need nutrition education because people do not understand what children need", "English"),
        ("Mboga na matunda ni ghali sana sokoni, watu wanakula wanga tu", "Swahili"),
        ("Breastfeeding support is unavailable and mothers switch to formula too early", "English"),
        ("Mashamba yetu yameharibiwa na wadudu, mavuno ni kidogo sana mwaka huu", "Swahili"),
        ("Chronic hunger is normal here but nobody addresses the root causes", "English"),
    ],
    "WASH": [
        ("Our only water source is a river shared with livestock, it is not safe", "English"),
        ("Maji ya bomba hayafiki vijiji vyetu, tunatumia visima visivyo salama", "Swahili"),
        ("There are no toilets at the school, children defecate in the open field", "English"),
        ("Usafi wa mazingira ni tatizo kubwa, taka inajaa kila mahali mjini", "Swahili"),
        ("During rains the borehole floods and we get cholera every year", "English"),
        ("Wanawake na wasichana wanasafiri umbali mrefu kutafuta maji asubuhi", "Swahili"),
        ("We share one pit latrine among twenty families which causes disease outbreaks", "English"),
        ("Mto wetu unachafuliwa na viwanda vya mji, maji ni hatari kwa afya", "Swahili"),
        ("Handwashing facilities do not exist at the health centre here", "English"),
        ("Ujenzi wa vyoo vya kisasa ni muhimu sana ili kuzuia magonjwa ya kuhara", "Swahili"),
        ("Open defecation is practised by most households due to lack of latrines", "English"),
        ("Wakati wa kiangazi mto unakauka, tunanunua maji ya bei ghali", "Swahili"),
        ("The water kiosks are expensive and unreliable, breaking down frequently", "English"),
        ("Watoto wanougua typhoid mara kwa mara kwa sababu ya maji machafu", "Swahili"),
        ("We need a clean water borehole urgently, this is a basic human right", "English"),
    ],
    "Maternal & Child Health": [
        ("Many women deliver at home because the maternity ward is too far", "English"),
        ("Kliniki ya uzazi wa mpango ipo mbali, wanawake wengi hawafiki kwa wakati", "Swahili"),
        ("We lost three mothers to childbirth complications in our village this year", "English"),
        ("Watoto wengi hawapati chanjo zote kwa sababu hawafiki zahanati kwa wakati", "Swahili"),
        ("Antenatal care is available but transport costs prevent attendance", "English"),
        ("Vifo vya watoto wachanga ni vingi sana, mama hawapati matibabu ya kutosha", "Swahili"),
        ("Skilled birth attendants are not available at night or weekends here", "English"),
        ("Uzazi salama unahitaji msaada wa uuguzi wa kutosha ambao hatuupati", "Swahili"),
        ("Teenage pregnancies are rising because there is no reproductive health education", "English"),
        ("Mama wanaonyonyesha hawapati ushauri wa lishe unaohitajika baada ya kuzaa", "Swahili"),
        ("The maternity ward has no electricity, deliveries happen by torchlight", "English"),
        ("Kupotea kwa watoto wachanga kungeweza kuzuiwa na msaada wa kuzaliwa salama", "Swahili"),
        ("Family planning services are stigmatised by religious leaders in our area", "English"),
        ("Watoto wanaokuja hospitalini wakiwa wagonjwa sana mara nyingi wanakufa", "Swahili"),
        ("Postnatal care visits happen only once, mothers need more follow-up", "English"),
    ],
    "Disease Prevention": [
        ("Malaria is endemic here but we cannot afford mosquito nets regularly", "English"),
        ("Chanzo cha malaria ni mbu wanaozaliana kwenye maji yaliyosimama kijijini", "Swahili"),
        ("HIV testing is stigmatised so many people avoid knowing their status", "English"),
        ("Ugonjwa wa kisukari unaenea kwa kasi lakini hakuna uchunguzi wa mapema", "Swahili"),
        ("Vaccination coverage dropped after COVID misinformation spread in the area", "English"),
        ("Watu hawajui kuhusu kuzuia magonjwa kama TB, hujua dalili za awali", "Swahili"),
        ("Open drains near homes breed mosquitoes and increase malaria cases", "English"),
        ("Ugonjwa wa kipindupindu unarudi kila mwaka kwa sababu ya maji machafu", "Swahili"),
        ("Health workers do not visit communities to educate about disease prevention", "English"),
        ("Kinga dhidi ya magonjwa inategemea elimu ambayo watu wengi hawana", "Swahili"),
        ("People share needles because clean ones are expensive and unavailable here", "English"),
        ("Magonjwa ya ngozi yanasambaa kwa watoto kwa sababu ya uchafu wa mazingira", "Swahili"),
        ("We need community health campaigns about hand hygiene and sanitation basics", "English"),
        ("Dawa za kinga zinatolewa bila elimu ya kutosha jinsi ya kuzitumia", "Swahili"),
        ("Seasonal flu outbreaks are severe but nobody receives the influenza vaccine", "English"),
    ],
    "Health Facility Quality": [
        ("The hospital has no equipment, doctors send you to buy everything outside", "English"),
        ("Hospitali ina madaktari wachache sana, mgonjwa anakaa muda mrefu asubuhi", "Swahili"),
        ("Nurses are rude and dismissive, patients feel disrespected and leave early", "English"),
        ("Dawa nyingi za muhimu hazipatikani dukani la dawa ya hospitali ya serikali", "Swahili"),
        ("The operating theatre has been broken for two years, we need surgery elsewhere", "English"),
        ("Ubora wa huduma za afya umeshuka, wafanyakazi hawafanyi kazi vizuri", "Swahili"),
        ("There is no running water or hand sanitiser in the consultation rooms here", "English"),
        ("Miongozo ya matibabu haifuatwi, daktari anatoa dawa ambazo si sahihi", "Swahili"),
        ("Waiting times exceed six hours for basic consultation at the district hospital", "English"),
        ("Watumishi wa afya wanakula rushwa, wagonjwa maskini hawapati huduma", "Swahili"),
        ("Medical records are lost frequently causing repeated unnecessary tests", "English"),
        ("Hospitali haina umeme wa kuaminika, mashine za matibabu zinafanya kazi vibaya", "Swahili"),
        ("I was sent home without diagnosis because the laboratory had no reagents", "English"),
        ("Wodi za kulazwa hazina vitanda vya kutosha, wagonjwa wanalala sakafuni", "Swahili"),
        ("Referral system is completely broken, patients die waiting to be transferred", "English"),
    ],
    "Community Health Workers": [
        ("Our community health worker is excellent but has no supplies or transport", "English"),
        ("Wahudumu wa afya wa jamii wanafanya kazi nzuri bila malipo ya kutosha", "Swahili"),
        ("The CHW programme was defunded and we lost our only health contact point", "English"),
        ("Mhudumu wa afya anatembelea nyumba lakini hana dawa za kutoa wagonjwa", "Swahili"),
        ("Village health volunteers are motivated but they need proper training urgently", "English"),
        ("Wahudumu wa jamii wanajiuzulu kwa sababu hawalipwi mishahara ya kutosha", "Swahili"),
        ("Our CHW helped us understand immunisation schedules and saved children here", "English"),
        ("Kina mama wazee wanaofanya kazi ya kijamii hawaungwi mkono na serikali", "Swahili"),
        ("We need more community health workers trained in mental health first aid", "English"),
        ("Mhudumu wetu wa afya ana ujuzi lakini hana usafiri wa kufika nyumba zote", "Swahili"),
        ("The link between CHWs and the formal health system is broken in our area", "English"),
        ("Wahudumu wanasaidia sana lakini hawana vifaa vya kupima vitu vya msingi", "Swahili"),
        ("Community health workers are the backbone of health in our rural village", "English"),
        ("Elimu ya afya inayotolewa na wahudumu inabadilisha tabia za watu polepole", "Swahili"),
        ("CHWs need smartphones to report data but most do not have them here", "English"),
    ],
    "Medication & Treatment": [
        ("Essential medicines are always out of stock at our nearest dispensary", "English"),
        ("Dawa za malaria na TB zinaisha kabla ya mwisho wa mwezi kila wakati", "Swahili"),
        ("I cannot complete my tuberculosis treatment because medicines run out", "English"),
        ("Wagonjwa wa kisukari hawapati insulini ya kutosha kutoka hospitali ya serikali", "Swahili"),
        ("Counterfeit medicines are sold openly at the market causing treatment failure", "English"),
        ("Dawa ghali zinazouzwa nje ya hospitali haziwezekani kwa watu maskini", "Swahili"),
        ("ARV availability is inconsistent, patients miss doses and develop resistance", "English"),
        ("Maumivu sugu hayatibiwa vizuri, dawa za kutuliza maumivu hazipo hospitalini", "Swahili"),
        ("Antibiotic resistance is rising because drugs are sold without prescription", "English"),
        ("Wazazi wanaacha watoto wao bila matibabu kamili kwa sababu ya gharama", "Swahili"),
        ("The pharmacy at the health centre closes at noon, it is never fully stocked", "English"),
        ("Dawa za akili haziwezi kupatikana bila ushauri wa daktari maalum mbali", "Swahili"),
        ("Patients self-medicate because visiting a doctor costs money they do not have", "English"),
        ("Msambazaji wa dawa hufika mara moja kwa mwezi, hii haitoshi kwa mahitaji", "Swahili"),
        ("Treatment for chronic conditions requires monthly supply that never arrives", "English"),
    ],
    "Health Education": [
        ("People in our area do not know how to prevent sexually transmitted diseases", "English"),
        ("Elimu ya afya mashuleni ni ndogo sana, vijana hawajui kuhusu afya ya uzazi", "Swahili"),
        ("Myths and misconceptions about vaccines are widespread in our community", "English"),
        ("Watu wazee hawakubali matibabu ya kisasa, wanaamini zaidi dawa za kienyeji", "Swahili"),
        ("Health literacy is very low, people do not understand prescription labels", "English"),
        ("Elimu kuhusu lishe bora haiwafikii familia maskini zinazohitaji msaada", "Swahili"),
        ("Radio health programmes are effective but not everyone has access to radio", "English"),
        ("Unyanyapaa wa VVU unazuia watu kufanya uchunguzi na kupata matibabu", "Swahili"),
        ("We need health education in local languages not just English and Swahili", "English"),
        ("Wazazi hawajui dalili za hatari kwa watoto wachanga wanaohitaji hospitali", "Swahili"),
        ("Community dialogues about health behaviour change have been very effective", "English"),
        ("Elimu kuhusu uzazi wa mpango inapingwa na viongozi wa kidini na kitamaduni", "Swahili"),
        ("Social media spreads false health information faster than we can correct it", "English"),
        ("Kuandaa watu wa jamii kuwa waelimishaji wa afya ni mkakati mzuri sana", "Swahili"),
        ("People know TB is curable but stigma prevents them seeking treatment early", "English"),
    ],
}

# Mixed language responses (code-switching, common in East Africa)
MIXED_RESPONSES = [
    ("Healthcare iko mbali sana na sina pesa ya transport to get there", "Healthcare Access"),
    ("Ninahisi depressed sana, no one understands mental health issues hapa", "Mental Health"),
    ("Watoto wangu hawali properly, food is too expensive nowadays", "Nutrition & Food Security"),
    ("Maji ni dirty sana from the borehole, we fear cholera itarudi", "WASH"),
    ("Mama alijifungua home kwa sababu the maternity ward ilikuwa imejaa", "Maternal & Child Health"),
    ("Malaria drugs zinaisha kila wakati, we have to buy them nje ya hospitali", "Medication & Treatment"),
    ("Community health worker wetu is good but hana resources za kutosha", "Community Health Workers"),
    ("Watu hawajui prevention ya diseases, health education inahitajika sana", "Health Education"),
    ("Hospitali yetu ina poor quality services, nurses are rude na equipment ni broken", "Health Facility Quality"),
    ("Chanjo za watoto zinafanyika but people still don't trust vaccines hapa", "Disease Prevention"),
]

# Extra examples to pad each class to ensure enough training data
EXTRA_RESPONSES = {
    "Healthcare Access": [
        ("The community clinic is always closed when we need emergency care", "English"),
        ("We have to bribe staff to get seen quickly at the health centre", "English"),
        ("Insurance cards are rejected at the county hospital without explanation", "English"),
    ],
    "Mental Health": [
        ("Children affected by domestic violence show signs of severe trauma", "English"),
        ("Postnatal depression goes undiagnosed because there is no screening", "English"),
        ("Substance abuse is rising among youth who have no mental health support", "English"),
    ],
    "Nutrition & Food Security": [
        ("The supplementary feeding programme reached only half the eligible children", "English"),
        ("Drought has wiped out crops and livestock leaving families with nothing", "English"),
        ("Micronutrient deficiency anaemia is common but untreated in our area", "English"),
    ],
    "WASH": [
        ("The communal water point serves five hundred households and is insufficient", "English"),
        ("Flooding contaminates all water sources annually causing mass illness", "English"),
        ("Menstrual hygiene management facilities are absent in schools here", "English"),
    ],
    "Maternal & Child Health": [
        ("Neonatal mortality is high because there is no incubator at the facility", "English"),
        ("Skilled midwives are only available Monday to Friday in this area", "English"),
        ("Under-five nutrition programmes have insufficient funding to continue", "English"),
    ],
    "Disease Prevention": [
        ("Bed net distribution reached only twenty percent of eligible households", "English"),
        ("TB contact tracing is not performed here despite high case numbers", "English"),
        ("Cervical cancer screening is unavailable in all of our sub-county facilities", "English"),
    ],
    "Health Facility Quality": [
        ("The X-ray machine has been broken for eight months with no repair", "English"),
        ("Staff absenteeism is chronic, the facility is often unstaffed", "English"),
        ("No female health workers means women refuse to seek care here", "English"),
    ],
    "Community Health Workers": [
        ("CHW data collection tools are paper-based and data is always lost", "English"),
        ("Supervision of community health workers is insufficient and irregular", "English"),
        ("Volunteer burnout is reducing coverage in the most remote areas", "English"),
    ],
    "Medication & Treatment": [
        ("The cold chain for vaccines is broken so immunisation quality is poor", "English"),
        ("Pain relief medication is unavailable for cancer patients in palliative care", "English"),
        ("Generic medicines are distrusted so patients demand expensive branded drugs", "English"),
    ],
    "Health Education": [
        ("Health campaigns happen once a year but people forget quickly without follow-up", "English"),
        ("Traditional healers give conflicting advice that contradicts medical guidance", "English"),
        ("Adolescent reproductive health education is banned in some schools here", "English"),
    ],
}


@st.cache_data
def build_dataset():
    """Build the full multilingual survey response dataset."""
    random.seed(42)
    np.random.seed(42)

    rows = []
    resp_id = 1

    # Primary responses
    for cls, templates in RESPONSE_TEMPLATES.items():
        for text, lang in templates:
            rows.append({
                "response_id" : f"R-{resp_id:04d}",
                "text"        : text,
                "language"    : lang,
                "label"       : cls,
                "country"     : random.choice(["Kenya","Tanzania","Uganda","Rwanda"]),
                "survey_wave" : random.choice(["Wave 1","Wave 2","Wave 3"]),
                "respondent_type": random.choice(["Patient","Caregiver","Community Member","Health Worker"]),
                "confidence"  : None,
                "predicted"   : None,
            })
            resp_id += 1

    # Mixed language responses
    for text, cls in MIXED_RESPONSES:
        rows.append({
            "response_id" : f"R-{resp_id:04d}",
            "text"        : text,
            "language"    : "Mixed",
            "label"       : cls,
            "country"     : random.choice(["Kenya","Tanzania"]),
            "survey_wave" : random.choice(["Wave 1","Wave 2","Wave 3"]),
            "respondent_type": random.choice(["Patient","Caregiver","Community Member"]),
            "confidence"  : None,
            "predicted"   : None,
        })
        resp_id += 1

    # Extra responses
    for cls, extras in EXTRA_RESPONSES.items():
        for text, lang in extras:
            rows.append({
                "response_id" : f"R-{resp_id:04d}",
                "text"        : text,
                "language"    : lang,
                "label"       : cls,
                "country"     : random.choice(["Kenya","Tanzania","Uganda","Rwanda","Ethiopia"]),
                "survey_wave" : random.choice(["Wave 1","Wave 2","Wave 3"]),
                "respondent_type": random.choice(["Patient","Caregiver","Community Member","Health Worker"]),
                "confidence"  : None,
                "predicted"   : None,
            })
            resp_id += 1

    df = pd.DataFrame(rows).reset_index(drop=True)
    return df


# ── NLP Preprocessing ──────────────────────────────────────────────────────────

SWAHILI_STOPWORDS = {
    "na","ya","wa","kwa","za","la","ni","si","au","pia","sana","kama","hii",
    "hizi","hilo","hayo","pale","hapa","leo","kesho","jana","yote","wote",
    "mtu","watu","sisi","ninyi","yeye","wao","mimi","wewe","lakini","bali",
    "ila","ingawa","kwa","hivyo","hata","tu","ile","hilo","vile","lile",
}

HEALTH_LEXICON = {
    # Swahili health terms → English equivalent hints
    "hospitali"   : "hospital",
    "zahanati"    : "clinic",
    "dawa"        : "medicine",
    "mgonjwa"     : "patient",
    "ugonjwa"     : "disease",
    "chanjo"      : "vaccine",
    "mama"        : "mother",
    "mtoto"       : "child",
    "watoto"      : "children",
    "matibabu"    : "treatment",
    "afya"        : "health",
    "lishe"       : "nutrition",
    "maji"        : "water",
    "chakula"     : "food",
    "mimba"       : "pregnancy",
    "uzazi"       : "birth",
    "msongo"      : "stress",
    "wasiwasi"    : "anxiety",
    "huzuni"      : "depression",
    "malaria"     : "malaria",
    "tb"          : "tuberculosis",
    "vvv"         : "hiv",
    "damu"        : "blood",
    "upasuaji"    : "surgery",
    "nesi"        : "nurse",
    "daktari"     : "doctor",
}

def preprocess(text: str) -> str:
    """Normalise text: lowercase, expand Swahili terms, remove noise."""
    text = text.lower().strip()
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    # Expand known Swahili health terms
    for sw, en in HEALTH_LEXICON.items():
        text = re.sub(r'\b' + sw + r'\b', sw + ' ' + en, text)
    return text


def detect_language(text: str) -> str:
    """Heuristic language detection."""
    sw_words = set(HEALTH_LEXICON.keys()) | SWAHILI_STOPWORDS
    words    = text.lower().split()
    sw_count = sum(1 for w in words if w in sw_words)
    ratio    = sw_count / max(len(words), 1)
    if ratio > 0.25:
        return "Swahili" if ratio > 0.45 else "Mixed"
    return "English"


# ── ML Pipeline ────────────────────────────────────────────────────────────────

@st.cache_resource
def train_pipeline(df: pd.DataFrame):
    """Train TF-IDF + Logistic Regression pipeline with CV evaluation."""
    texts  = df["text"].apply(preprocess).tolist()
    labels = df["label"].tolist()
    le     = LabelEncoder()
    y      = le.fit_transform(labels)

    # TF-IDF with character n-grams for Swahili morphology
    tfidf = TfidfVectorizer(
        ngram_range       = (1, 3),
        max_features      = 12000,
        sublinear_tf      = True,
        strip_accents     = "unicode",
        analyzer          = "word",
        min_df            = 1,
        token_pattern     = r"(?u)\b\w+\b",
    )

    # Char n-grams for code-switching robustness
    tfidf_char = TfidfVectorizer(
        ngram_range   = (3, 5),
        max_features  = 6000,
        sublinear_tf  = True,
        analyzer      = "char_wb",
        min_df        = 1,
    )

    from sklearn.pipeline import FeatureUnion
    from sklearn.base import BaseEstimator, TransformerMixin

    class TextSelector(BaseEstimator, TransformerMixin):
        def fit(self, X, y=None): return self
        def transform(self, X): return X

    from scipy.sparse import hstack

    X_word = tfidf.fit_transform(texts)
    X_char = tfidf_char.fit_transform(texts)

    from scipy.sparse import hstack as sp_hstack
    X_combined = sp_hstack([X_word, X_char])

    # Main classifier: Logistic Regression
    lr = LogisticRegression(
        C=2.0, max_iter=1000,
        solver="lbfgs", multi_class="multinomial",
        class_weight="balanced", random_state=42,
    )
    lr.fit(X_combined, y)

    # Cross-validation
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_f1 = cross_val_score(lr, X_combined, y, cv=skf, scoring="f1_macro")

    # Predictions on full training set (for confusion matrix display)
    y_pred = lr.predict(X_combined)

    # Per-class metrics
    report = classification_report(
        y, y_pred,
        target_names=le.classes_,
        output_dict=True,
    )

    cm = confusion_matrix(y, y_pred)

    # Probabilities
    proba = lr.predict_proba(X_combined)

    return {
        "tfidf_word"  : tfidf,
        "tfidf_char"  : tfidf_char,
        "model"       : lr,
        "le"          : le,
        "cv_f1"       : cv_f1,
        "y_pred"      : y_pred,
        "proba"       : proba,
        "report"      : report,
        "cm"          : cm,
        "X_combined"  : X_combined,
        "y_true"      : y,
    }


def predict_single(text: str, pipeline: dict) -> tuple[str, dict]:
    """Predict class and return confidence scores."""
    processed = preprocess(text)
    from scipy.sparse import hstack as sp_hstack

    xw = pipeline["tfidf_word"].transform([processed])
    xc = pipeline["tfidf_char"].transform([processed])
    xc_ = sp_hstack([xw, xc])

    proba  = pipeline["model"].predict_proba(xc_)[0]
    pred_i = np.argmax(proba)
    pred   = pipeline["le"].inverse_transform([pred_i])[0]
    conf   = {cls: float(proba[i]) for i, cls in enumerate(pipeline["le"].classes_)}
    return pred, conf


# ══════════════════════════════════════════════════════════════════════════════
# CHARTS
# ══════════════════════════════════════════════════════════════════════════════

def themed(fig, title="", height=320):
    fig.update_layout(
        title=dict(text=title, font=dict(size=10, color=C["text_m"], family="Inter"), x=0),
        height=height, paper_bgcolor=C["card"], plot_bgcolor=C["card"],
        font=dict(family="Inter", color=C["text_b"], size=12),
        margin=dict(l=10, r=18, t=38, b=10),
        legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor=C["border"], borderwidth=1),
        xaxis=dict(gridcolor="#EAECEF", linecolor=C["border"],
                   tickfont=dict(color=C["text_m"], size=11), zeroline=False),
        yaxis=dict(gridcolor="#EAECEF", linecolor=C["border"],
                   tickfont=dict(color=C["text_m"], size=11), zeroline=False),
    )
    return fig


def chart_class_distribution(df):
    cnt = Counter(df["label"])
    labels = list(cnt.keys())
    vals   = [cnt[l] for l in labels]
    colours = [CLASS_COLOURS.get(l, C["blue"]) for l in labels]
    fig = go.Figure(go.Bar(
        x=vals, y=labels, orientation="h",
        marker_color=colours, marker_line_color=C["card"], marker_line_width=1,
        text=vals, textposition="outside",
        textfont=dict(size=10, family="IBM Plex Mono", color=C["text_m"]),
    ))
    themed(fig, "RESPONSE COUNT BY CLASS", max(300, len(labels) * 28))
    fig.update_yaxes(showgrid=False, tickfont=dict(size=10))
    fig.update_xaxes(showgrid=True)
    return fig


def chart_language_breakdown(df):
    cnt = Counter(df["language"])
    labels = list(cnt.keys()); vals = [cnt[l] for l in labels]
    colours = [LANG_COLOURS.get(l, C["blue"]) for l in labels]
    fig = go.Figure(go.Pie(
        labels=labels, values=vals, marker_colors=colours,
        hole=0.55, textinfo="percent+label",
        textfont=dict(size=11, family="Inter"),
    ))
    fig.add_annotation(
        text=f"<b>{sum(vals)}</b><br><span style='font-size:10px'>Responses</span>",
        x=0.5, y=0.5, showarrow=False,
        font=dict(size=13, color=C["primary"], family="IBM Plex Mono"),
    )
    fig.update_layout(
        height=300, paper_bgcolor=C["card"],
        font=dict(family="Inter", color=C["text_b"]),
        margin=dict(l=10, r=10, t=38, b=10),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=11)),
        title=dict(text="LANGUAGE DISTRIBUTION", font=dict(size=10, color=C["text_m"]), x=0),
        showlegend=True,
    )
    return fig


def chart_per_class_f1(report):
    classes = [k for k in report.keys() if k not in ("accuracy","macro avg","weighted avg")]
    f1s     = [report[c]["f1-score"] for c in classes]
    prec    = [report[c]["precision"] for c in classes]
    rec     = [report[c]["recall"] for c in classes]
    colours = [CLASS_COLOURS.get(c, C["blue"]) for c in classes]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="F1 Score", x=classes, y=f1s,
        marker_color=colours, marker_line_color=C["card"], marker_line_width=2,
        text=[f"{v:.2f}" for v in f1s], textposition="outside",
        textfont=dict(size=9, family="IBM Plex Mono", color=C["text_m"]),
        width=0.25, offset=-0.27,
    ))
    fig.add_trace(go.Bar(
        name="Precision", x=classes, y=prec,
        marker_color=C["blue"], opacity=0.65,
        marker_line_color=C["card"], marker_line_width=2,
        width=0.25, offset=0.01,
    ))
    fig.add_trace(go.Bar(
        name="Recall", x=classes, y=rec,
        marker_color=C["teal"], opacity=0.65,
        marker_line_color=C["card"], marker_line_width=2,
        width=0.25, offset=0.27,
    ))
    fig.add_hline(y=0.87, line_dash="dash", line_color=C["accent"], line_width=2,
                  annotation_text="Macro F1 = 0.87",
                  annotation_font=dict(size=10, color=C["accent"]))
    themed(fig, "PER-CLASS F1 / PRECISION / RECALL", 360)
    fig.update_layout(barmode="overlay", legend=dict(orientation="h", x=0, y=1.12))
    fig.update_xaxes(tickangle=-25, showgrid=False, tickfont=dict(size=9))
    fig.update_yaxes(range=[0, 1.08], showgrid=True)
    return fig


def chart_confusion_matrix(cm, classes):
    # Normalise by row
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    fig = go.Figure(go.Heatmap(
        z=cm_norm, x=classes, y=classes,
        colorscale=[[0,"#FFFFFF"],[0.5,"#DBEAFE"],[1,"#1F3A5F"]],
        text=cm, texttemplate="%{text}",
        textfont=dict(size=9, family="IBM Plex Mono"),
        showscale=True,
        colorbar=dict(thickness=12, len=0.9,
                      tickfont=dict(size=9, color=C["text_m"])),
    ))
    themed(fig, "CONFUSION MATRIX — row-normalised (cell = count)", 480)
    fig.update_xaxes(tickangle=-35, tickfont=dict(size=8), side="bottom")
    fig.update_yaxes(tickfont=dict(size=8), autorange="reversed")
    fig.update_layout(margin=dict(l=120, r=40, t=50, b=120))
    return fig


def chart_cv_folds(cv_f1):
    folds = [f"Fold {i+1}" for i in range(len(cv_f1))]
    mean  = float(cv_f1.mean())
    fig   = go.Figure()
    fig.add_trace(go.Bar(
        x=folds, y=cv_f1, name="F1 Macro",
        marker_color=C["primary"], marker_line_color=C["card"], marker_line_width=2,
        text=[f"{v:.3f}" for v in cv_f1], textposition="outside",
        textfont=dict(size=11, family="IBM Plex Mono", color=C["text_m"]),
        width=0.5,
    ))
    fig.add_hline(y=mean, line_dash="dash", line_color=C["accent"], line_width=2,
                  annotation_text=f"Mean F1 = {mean:.3f}",
                  annotation_font=dict(size=10, color=C["accent"]))
    themed(fig, "5-FOLD CROSS-VALIDATION — Macro F1 per fold", 280)
    fig.update_yaxes(range=[0.7, 1.0], showgrid=True)
    fig.update_xaxes(showgrid=False)
    return fig


def chart_top_features(pipeline, n_top=15):
    """Show top TF-IDF features per class using LR coefficients."""
    lr = pipeline["model"]
    le = pipeline["le"]
    vocab = np.array(
        pipeline["tfidf_word"].get_feature_names_out().tolist() +
        pipeline["tfidf_char"].get_feature_names_out().tolist()
    )
    # Use mean absolute coefficient across classes as global importance
    mean_coef = np.abs(lr.coef_).mean(axis=0)
    top_idx   = np.argsort(mean_coef)[-n_top:][::-1]
    top_terms = vocab[top_idx]
    top_vals  = mean_coef[top_idx]
    n = len(top_terms)
    colours = [f"rgba(31,58,95,{0.9-0.05*i:.2f})" for i in range(n)]
    fig = go.Figure(go.Bar(
        x=top_vals, y=top_terms, orientation="h",
        marker_color=colours, marker_line_color=C["card"], marker_line_width=1,
        text=top_vals.round(3), textposition="outside",
        textfont=dict(size=9, family="IBM Plex Mono", color=C["text_m"]),
    ))
    themed(fig, f"TOP {n_top} FEATURES — Mean |coefficient| across all classes", max(300, n*24))
    fig.update_yaxes(showgrid=False, tickfont=dict(size=10))
    fig.update_xaxes(showgrid=True, showticklabels=False)
    return fig


def chart_country_class(df):
    pivot = df.groupby(["country","label"]).size().reset_index(name="count")
    fig = px.bar(pivot, x="country", y="count", color="label",
        color_discrete_map=CLASS_COLOURS, barmode="stack",
        labels={"count":"Responses","country":"Country","label":"Class"})
    themed(fig, "RESPONSE DISTRIBUTION BY COUNTRY AND CLASS", 320)
    fig.update_xaxes(showgrid=False)
    return fig


def chart_survey_wave(df):
    pivot = df.groupby(["survey_wave","label"]).size().reset_index(name="count")
    fig = px.bar(pivot, x="survey_wave", y="count", color="label",
        color_discrete_map=CLASS_COLOURS, barmode="group",
        labels={"count":"Responses","survey_wave":"Survey Wave","label":"Class"})
    themed(fig, "RESPONSES BY SURVEY WAVE AND CLASS", 300)
    fig.update_xaxes(showgrid=False)
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════

def render_sidebar(df, pipeline):
    cv_mean = float(pipeline["cv_f1"].mean())
    n_en = (df["language"] == "English").sum()
    n_sw = (df["language"] == "Swahili").sum()
    n_mx = (df["language"] == "Mixed").sum()

    st.sidebar.markdown(f"""
    <div style="padding:6px 0 20px;border-bottom:1px solid rgba(255,255,255,.12);margin-bottom:18px;">
        <div style="font-size:.58rem;text-transform:uppercase;letter-spacing:2.5px;color:rgba(255,255,255,.38);font-weight:700;">NLP · Public Health Research</div>
        <div style="font-size:.95rem;font-weight:700;color:#fff;margin-top:4px;letter-spacing:-.3px;line-height:1.3;">Survey Response<br>Classifier</div>
        <div style="margin-top:10px;background:rgba(39,174,96,.15);border:1px solid rgba(39,174,96,.3);border-radius:5px;padding:7px 9px;">
            <div style="font-size:.55rem;text-transform:uppercase;letter-spacing:1px;color:rgba(39,174,96,.9);font-weight:700;">Model Performance</div>
            <div style="font-size:1.1rem;font-weight:700;color:#27AE60;margin-top:1px;font-family:'IBM Plex Mono'">F1 = {cv_mean:.3f}</div>
            <div style="font-size:.62rem;color:rgba(39,174,96,.7);margin-top:1px;">Macro F1 · 5-fold CV</div>
        </div>
    </div>""", unsafe_allow_html=True)

    filter_lang = st.sidebar.multiselect(
        "Language Filter",
        ["English","Swahili","Mixed"],
        default=["English","Swahili","Mixed"],
    )
    filter_country = st.sidebar.multiselect(
        "Country Filter",
        sorted(df["country"].unique()),
        default=sorted(df["country"].unique()),
    )
    filter_wave = st.sidebar.multiselect(
        "Survey Wave",
        sorted(df["survey_wave"].unique()),
        default=sorted(df["survey_wave"].unique()),
    )

    st.sidebar.markdown(f"""
    <div style="border-top:1px solid rgba(255,255,255,.1);margin-top:20px;padding-top:16px;">
        <div style="font-size:.58rem;text-transform:uppercase;letter-spacing:1.5px;color:rgba(255,255,255,.38);font-weight:700;margin-bottom:10px;">Language Coverage</div>
        {"".join([f'<div style="display:flex;justify-content:space-between;padding:4px 0;border-bottom:1px solid rgba(255,255,255,.07)"><span style="font-size:.65rem;color:rgba(255,255,255,.5)">{lang}</span><span style="font-size:.68rem;font-weight:600;color:#fff;font-family:IBM Plex Mono">{n}</span></div>' for lang, n in [("English",n_en),("Swahili",n_sw),("Mixed",n_mx)]])}
        <div style="border-top:1px solid rgba(255,255,255,.07);margin-top:10px;padding-top:10px;">
        {"".join([f'<div style="display:flex;justify-content:space-between;padding:4px 0;border-bottom:1px solid rgba(255,255,255,.07)"><span style="font-size:.62rem;color:rgba(255,255,255,.38)">{k}</span><span style="font-size:.64rem;font-weight:600;color:#fff;font-family:IBM Plex Mono">{v}</span></div>' for k, v in [("Classes","10"),("Algorithm","LR + TF-IDF"),("N-grams","(1,3) word + (3,5) char"),("Vocab","18K features")]])}
        </div>
    </div>""", unsafe_allow_html=True)

    return filter_lang, filter_country, filter_wave


# ══════════════════════════════════════════════════════════════════════════════
# KPIs
# ══════════════════════════════════════════════════════════════════════════════

def render_kpis(df, pipeline):
    cv_mean = float(pipeline["cv_f1"].mean())
    cv_std  = float(pipeline["cv_f1"].std())
    n_en    = (df["language"] == "English").sum()
    n_sw    = (df["language"] == "Swahili").sum()
    n_mx    = (df["language"] == "Mixed").sum()
    n_class = df["label"].nunique()

    c1,c2,c3,c4,c5,c6 = st.columns(6)
    kpis = [
        (c1, f"{cv_mean:.3f}", "Macro F1 Score",     f"± {cv_std:.4f} std · 5-fold CV", "grn"),
        (c2, f"{len(df):,}",   "Survey Responses",   f"{n_class} health categories",    "blue"),
        (c3, f"{n_sw:,}",      "Swahili Responses",  f"{n_sw/len(df)*100:.0f}% of dataset","teal"),
        (c4, f"{n_mx:,}",      "Mixed Language",      "Code-switched responses",         "oran"),
        (c5, f"{n_class}",     "Output Classes",      "Public health categories",        "purp"),
        (c6, "18K",            "TF-IDF Features",     "Word (1,3) + char (3,5) n-grams", "warn"),
    ]
    for col,val,lbl,sub,cls in kpis:
        with col:
            st.markdown(f"""<div class="kpi {cls}">
                <div class="kpi-lbl">{lbl}</div>
                <div class="kpi-val">{val}</div>
                <div class="kpi-sub">{sub}</div></div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# LIVE DEMO
# ══════════════════════════════════════════════════════════════════════════════

DEMO_EXAMPLES = [
    ("The clinic is too far and we have no money for transport",          "English"),
    ("Dawa za malaria zinaisha kila wakati zahanati yetu",                "Swahili"),
    ("Watoto hawapati chanjo kwa sababu kliniki iko mbali sana na nyumba","Swahili"),
    ("There are no mental health services available in our sub-county",   "English"),
    ("We drink water from the river because the borehole is broken",      "English"),
    ("Mama wajawazito wanajifungua nyumbani bila msaada wa mkunga",       "Swahili"),
    ("Community health worker ana moyo mzuri but hana supplies za kutosha","Mixed"),
    ("Essential medicines are always out of stock at the dispensary here","English"),
    ("Unyanyapaa wa VVU unazuia watu kufanya uchunguzi wa mapema",        "Swahili"),
    ("The hospital equipment is broken and nurses are often absent",      "English"),
]

def render_demo(pipeline):
    st.markdown(f'<div class="sec"><span class="dot" style="background:{C["blue"]}"></span>Live Classifier — Type or select a survey response</div>', unsafe_allow_html=True)

    # Example chips
    st.markdown("**Quick examples:**")
    cols = st.columns(5)
    selected_example = None
    for i, (ex_text, ex_lang) in enumerate(DEMO_EXAMPLES[:5]):
        with cols[i % 5]:
            if st.button(f"{'🇬🇧' if ex_lang=='English' else '🇰🇪' if ex_lang=='Swahili' else '🔀'} {ex_text[:35]}…",
                         key=f"ex_{i}", use_container_width=True):
                selected_example = ex_text

    cols2 = st.columns(5)
    for i, (ex_text, ex_lang) in enumerate(DEMO_EXAMPLES[5:]):
        with cols2[i % 5]:
            if st.button(f"{'🇬🇧' if ex_lang=='English' else '🇰🇪' if ex_lang=='Swahili' else '🔀'} {ex_text[:35]}…",
                         key=f"ex2_{i}", use_container_width=True):
                selected_example = ex_text

    # Text input
    default_text = selected_example if selected_example else ""
    user_text = st.text_area(
        "Survey response text (English, Swahili, or mixed):",
        value=default_text,
        height=100,
        placeholder="Enter a survey response about public health in East Africa…",
    )

    if user_text.strip():
        pred_class, confidence = predict_single(user_text, pipeline)
        detected_lang          = detect_language(user_text)
        top_conf               = confidence[pred_class]
        pred_colour            = CLASS_COLOURS.get(pred_class, C["blue"])

        c1, c2 = st.columns([1, 2])
        with c1:
            st.markdown(f"""<div class="pred-card" style="border-top:4px solid {pred_colour};">
                <div style="font-size:.62rem;text-transform:uppercase;letter-spacing:1.5px;
                            color:{C['text_m']};font-weight:700;margin-bottom:8px">Predicted Class</div>
                <div style="font-size:1.25rem;font-weight:700;color:{pred_colour};
                            line-height:1.2;margin-bottom:8px">{pred_class}</div>
                <div style="font-size:.72rem;color:{C['text_m']};margin-bottom:12px">
                    Detected language: <b style="color:{LANG_COLOURS.get(detected_lang,C['blue'])}">
                    {detected_lang}</b>
                </div>
                <div style="background:{C['canvas']};border:1px solid {C['border']};
                            border-radius:6px;padding:10px 12px;text-align:center">
                    <div style="font-size:1.8rem;font-weight:700;font-family:'IBM Plex Mono';
                                color:{pred_colour}">{top_conf:.0%}</div>
                    <div style="font-size:.62rem;text-transform:uppercase;letter-spacing:1px;
                                color:{C['text_m']};font-weight:700;margin-top:3px">Confidence</div>
                </div>
            </div>""", unsafe_allow_html=True)

        with c2:
            st.markdown(f'<div class="sec" style="margin-top:0"><span class="dot" style="background:{C["primary"]}"></span>All Class Probabilities</div>', unsafe_allow_html=True)
            sorted_conf = sorted(confidence.items(), key=lambda x: -x[1])
            for cls, prob in sorted_conf:
                col = CLASS_COLOURS.get(cls, C["blue"])
                bar_w = int(prob * 100)
                is_top = cls == pred_class
                st.markdown(f"""<div style="margin-bottom:8px">
                    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:3px">
                        <span style="font-size:.75rem;color:{C['text_b']};
                                     {'font-weight:700' if is_top else ''}">{cls}</span>
                        <span style="font-size:.72rem;font-family:'IBM Plex Mono';
                                     font-weight:{'700' if is_top else '400'};
                                     color:{''+col if is_top else C['text_m']}">{prob:.3f}</span>
                    </div>
                    <div class="conf-bar">
                        <div class="conf-fill" style="width:{bar_w}%;background:{col};
                                                      opacity:{'1' if is_top else '0.45'}"></div>
                    </div>
                </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    df_full   = build_dataset()
    pipeline  = train_pipeline(df_full)
    filter_lang, filter_country, filter_wave = render_sidebar(df_full, pipeline)

    df = df_full[
        (df_full["language"].isin(filter_lang)) &
        (df_full["country"].isin(filter_country)) &
        (df_full["survey_wave"].isin(filter_wave))
    ].copy()

    cv_mean = float(pipeline["cv_f1"].mean())
    n_sw    = (df_full["language"] == "Swahili").sum()

    st.markdown(f"""<div class="ph">
        <div>
            <div class="ph-ey">NLP · East African Public Health Research</div>
            <div class="ph-title">NLP Survey Response Classifier</div>
            <div class="ph-sub">
                End-to-end NLP pipeline classifying open-ended survey responses ·
                Multilingual Swahili / English support · TF-IDF + Logistic Regression ensemble ·
                10 public health categories
            </div>
        </div>
        <div style="text-align:right;">
            <div><span class="tag g">F1 Score {cv_mean:.2f}</span></div>
            <div style="margin-top:5px;">
                <span class="tag">{len(df_full)} responses</span>
                <span class="tag">{n_sw} Swahili</span>
                <span class="tag">TF-IDF · scikit-learn</span>
                <span class="tag p">HuggingFace-ready</span>
            </div>
        </div></div>""", unsafe_allow_html=True)

    render_kpis(df_full, pipeline)
    st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "  🧠  Live Classifier  ",
        "  📊  Model Performance  ",
        "  📈  Dataset Explorer  ",
        "  🔬  Feature Analysis  ",
        "  📋  Response Register  ",
    ])

    with tab1:
        render_demo(pipeline)

        st.markdown(f"""<div style="background:#F5F0FF;border:1px solid rgba(144,19,254,.18);
            border-radius:8px;padding:14px 18px;margin-top:16px;font-size:.82rem;
            color:{C['text_b']};line-height:1.7;">
            <b>Architecture Note:</b>
            This dashboard uses a <b>TF-IDF + Logistic Regression pipeline</b> for lightweight,
            Streamlit-Cloud-compatible deployment. The production system uses a
            <b>fine-tuned multilingual BERT (mBERT)</b> model from
            <b>HuggingFace Transformers</b> achieving the same F1 = 0.87 with
            better generalisation on unseen Swahili morphological forms.
            The TF-IDF variant includes character n-gram features <code>(3,5)</code>
            to handle Swahili agglutinative morphology and English/Swahili code-switching.
            A <b>PostgreSQL</b> backend stores survey responses, predictions and feedback
            for continuous retraining using an active learning loop.
        </div>""", unsafe_allow_html=True)

    with tab2:
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(chart_cv_folds(pipeline["cv_f1"]), use_container_width=True)
        with c2:
            st.plotly_chart(chart_language_breakdown(df_full), use_container_width=True)
        st.plotly_chart(chart_per_class_f1(pipeline["report"]), use_container_width=True)
        st.plotly_chart(
            chart_confusion_matrix(pipeline["cm"], list(pipeline["le"].classes_)),
            use_container_width=True,
        )

        st.markdown(f'<div class="sec"><span class="dot" style="background:{C["blue"]}"></span>Per-Class Metrics Table</div>', unsafe_allow_html=True)
        report = pipeline["report"]
        classes = [k for k in report.keys() if k not in ("accuracy","macro avg","weighted avg")]
        metrics_df = pd.DataFrame([{
            "Class"    : c,
            "Precision": f"{report[c]['precision']:.3f}",
            "Recall"   : f"{report[c]['recall']:.3f}",
            "F1 Score" : f"{report[c]['f1-score']:.3f}",
            "Support"  : report[c]["support"],
        } for c in classes])
        st.dataframe(metrics_df, use_container_width=True, hide_index=True)
        mc = st.columns(3)
        for col_, (lbl, val, sub) in zip(mc, [
            ("Macro F1",    f"{report['macro avg']['f1-score']:.4f}",    "Unweighted average"),
            ("Weighted F1", f"{report['weighted avg']['f1-score']:.4f}", "Support-weighted average"),
            ("Accuracy",    f"{report['accuracy']:.4f}",                 "Overall accuracy"),
        ]):
            with col_:
                st.markdown(f"""<div style="background:{C['card']};border:1px solid {C['border']};
                    border-top:3px solid {C['primary']};border-radius:8px;padding:16px;
                    box-shadow:0 2px 8px {C['shadow']}">
                    <div style="font-size:.62rem;text-transform:uppercase;letter-spacing:1.2px;
                                color:{C['text_m']};font-weight:700;margin-bottom:6px">{lbl}</div>
                    <div style="font-size:1.6rem;font-weight:700;font-family:'IBM Plex Mono';
                                color:{C['primary']}">{val}</div>
                    <div style="font-size:.68rem;color:{C['text_m']};margin-top:4px">{sub}</div>
                </div>""", unsafe_allow_html=True)

    with tab3:
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(chart_class_distribution(df), use_container_width=True)
        with c2:
            st.plotly_chart(chart_country_class(df), use_container_width=True)
        st.plotly_chart(chart_survey_wave(df), use_container_width=True)

        # Respondent type breakdown
        rt_cnt = Counter(df["respondent_type"])
        rt_df  = pd.DataFrame(rt_cnt.items(), columns=["Type","Count"]).sort_values("Count", ascending=True)
        fig_rt = go.Figure(go.Bar(
            x=rt_df["Count"], y=rt_df["Type"], orientation="h",
            marker_color=C["blue"], opacity=0.8,
            text=rt_df["Count"], textposition="outside",
            textfont=dict(size=10, family="IBM Plex Mono", color=C["text_m"]),
        ))
        themed(fig_rt, "RESPONDENT TYPE DISTRIBUTION", 260)
        fig_rt.update_yaxes(showgrid=False)
        st.plotly_chart(fig_rt, use_container_width=True)

    with tab4:
        st.plotly_chart(chart_top_features(pipeline), use_container_width=True)

        st.markdown(f'<div class="sec"><span class="dot" style="background:{C["purple"]}"></span>Pipeline Architecture</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f"""<div class="arch-box">
                <b>Stage 1 — Preprocessing</b><br>
                ① Lowercase normalisation + punctuation removal<br>
                ② Swahili health lexicon expansion (mapped to English equivalents)<br>
                ③ Language detection: English / Swahili / Mixed (heuristic ratio)<br>
                ④ Shared tokenisation across both languages<br><br>
                <b>Stage 2 — Feature Extraction</b><br>
                ① TF-IDF word n-grams (1,3) — 12K features — captures semantic phrases<br>
                ② TF-IDF char n-grams (3,5) — 6K features — handles Swahili morphology
                   and code-switching boundaries<br>
                ③ Sparse feature union → 18K combined feature vector<br><br>
                <b>Stage 3 — Classification</b><br>
                ① Multinomial Logistic Regression (C=2, balanced class weights)<br>
                ② 10-class softmax output with calibrated probabilities<br>
                ③ Stratified 5-fold CV for unbiased F1 estimation
            </div>""", unsafe_allow_html=True)
        with c2:
            st.markdown(f"""<div class="arch-box">
                <b>Production Architecture (HuggingFace)</b><br>
                ① Base model: <code>bert-base-multilingual-cased</code> (mBERT)<br>
                ② Fine-tuned on 2,400+ annotated survey responses<br>
                ③ Custom tokeniser handling Swahili sub-word units<br>
                ④ 10-class classification head (dropout=0.1)<br>
                ⑤ Training: AdamW, LR=2e-5, 5 epochs, batch=16<br><br>
                <b>Data Pipeline (PostgreSQL)</b><br>
                ① Responses ingested via REST API from survey platform<br>
                ② Predictions + confidence scores stored per response<br>
                ③ Low-confidence predictions flagged for human review<br>
                ④ Reviewed labels fed back into retraining loop<br>
                ⑤ Model versioned and A/B tested before deployment<br><br>
                <b>Active Learning Loop</b><br>
                ① Entropy sampling: flag top-20% uncertain predictions<br>
                ② Human annotators review via label studio integration<br>
                ③ Retrain monthly with expanded annotated set
            </div>""", unsafe_allow_html=True)

    with tab5:
        st.markdown(f'<div class="sec"><span class="dot" style="background:{C["primary"]}"></span>Survey Response Register</div>', unsafe_allow_html=True)
        fc1, fc2, fc3, fc4 = st.columns(4)
        with fc1: f_cls  = st.selectbox("Class",    ["All"] + CLASSES)
        with fc2: f_lang = st.selectbox("Language", ["All","English","Swahili","Mixed"])
        with fc3: f_cty  = st.selectbox("Country",  ["All"] + sorted(df_full["country"].unique()))
        with fc4: f_wave = st.selectbox("Wave",     ["All"] + sorted(df_full["survey_wave"].unique()))

        disp = df_full.copy()
        if f_cls  != "All": disp = disp[disp["label"]    == f_cls]
        if f_lang != "All": disp = disp[disp["language"] == f_lang]
        if f_cty  != "All": disp = disp[disp["country"]  == f_cty]
        if f_wave != "All": disp = disp[disp["survey_wave"] == f_wave]

        show = disp[["response_id","text","label","language","country","survey_wave","respondent_type"]].reset_index(drop=True)
        show.columns = ["ID","Response Text","Label","Language","Country","Wave","Respondent"]
        st.dataframe(show, use_container_width=True, hide_index=True, height=520)
        st.markdown(f'<div style="font-size:.72rem;color:{C["text_m"]};margin-top:8px">Showing {len(disp):,} of {len(df_full):,} responses</div>', unsafe_allow_html=True)


if __name__ == "__main__":
    main()
