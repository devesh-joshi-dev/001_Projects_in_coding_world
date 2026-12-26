"""
dashboard.py  -  a simple dashboard for the vehicle diagnostic project

How to run (from the project folder):
    streamlit run dashboard/dashboard.py

Streamlit is only used to draw the page (buttons, lists, charts).
All the thinking (model, questions, costs) comes from our own code in src/.
"""

import json
import os
import sys

import pandas as pd
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # the project folder
sys.path.insert(0, ROOT)
from src.diagnose import Diagnoser
from src.lookup import SEGMENT_OF_MAKE

st.set_page_config(page_title='Vehicle Diagnostic Dashboard', layout='wide')


@st.cache_resource            # load the model only once, not at every click
def load_engine():
    return Diagnoser(ROOT)


engine = load_engine()


def read_json(name):
    path = os.path.join(ROOT, 'reports', name)
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


st.title('Vehicle Diagnostic Dashboard')
st.warning('A student learning project. The data is synthetic (made by a program), so this is NOT real repair advice. '
           'Cars only: 12 makes, a small number of models.')

# =============== Sidebar: the vehicle ===============
st.sidebar.header('Your car')
make = st.sidebar.selectbox('Make', sorted(engine.models_of_make))
model_name = st.sidebar.selectbox('Model', engine.models_of_make[make])
year = st.sidebar.slider('Year', 2008, 2024, 2018)
mileage = st.sidebar.number_input('Kilometres driven', min_value=0, max_value=400000, value=80000, step=5000)
st.sidebar.info('Segment for the price: **%s**\n\nIn this data the car details do not change the diagnosis. '
                'They are used only to choose the price level.' % SEGMENT_OF_MAKE[make])

tab_diagnose, tab_quality, tab_data = st.tabs(['1. Diagnose', '2. How good is it?', '3. About the data'])

# =============== Tab 1: diagnose ===============
with tab_diagnose:
    st.subheader('Step 1: what is wrong with the car?')
    symptoms = st.multiselect('Choose 1 to 3 symptoms (you can type to search)', engine.symptom_names, max_selections=3)

    # Keep the answers in the memory of the page. If the symptoms change, start again.
    if st.session_state.get('symptoms') != symptoms:
        st.session_state['symptoms'] = list(symptoms)
        st.session_state['answers'] = {}
        st.session_state['asked'] = []

    if len(symptoms) == 0:
        st.info('Choose at least one symptom to start.')
    else:
        answers = st.session_state['answers']
        asked = st.session_state['asked']
        x = engine.vector(symptoms, answers)
        top3 = engine.top(x, 3)
        best_name, best_p = top3[0]

        left, right = st.columns([3, 2])
        with left:
            st.subheader('Step 2: the 3 most likely diagnoses')
            chart = pd.DataFrame({'Diagnosis': [n for n, p in top3], 'Probability': [p for n, p in top3]})
            st.dataframe(chart, hide_index=True, width='stretch',
                         column_config={'Probability': st.column_config.ProgressColumn(
                             'Probability', min_value=0.0, max_value=1.0, format='percent')})
            if best_p >= 0.6:
                st.success('Fairly sure: **%s** (%.0f%%)' % (best_name, 100 * best_p))
            elif best_p >= 0.4:
                st.info('Possible: **%s** (%.0f%%). A follow-up question can help.' % (best_name, 100 * best_p))
            else:
                st.warning('Not sure yet (%.0f%%). Please answer the follow-up questions, or look at all 3 diagnoses.' % (100 * best_p))
            st.caption('In our test, when the model was 80% or more sure it was right about 99% of the time; '
                       'below 40% it was right about half the time.')

        with right:
            st.subheader('Follow-up question')
            nxt = engine.next_question(x, asked)
            if nxt is None:
                st.write('No more questions needed.')
            else:
                question, options, gain = nxt
                st.write('**%s**' % question)
                choice = st.radio('Your answer', options + ['Not sure / skip'], index=len(options), key='radio_%d' % len(asked))
                if st.button('Submit answer'):
                    asked.append(question)
                    if choice != 'Not sure / skip':
                        answers[question] = choice
                    st.rerun()
            if len(asked) > 0:
                st.caption('Questions so far: %d (answered: %d)' % (len(asked), len(answers)))

        # ----- details of the best diagnosis -----
        st.subheader('Step 3: details of the best diagnosis')
        pick = st.selectbox('Show details for', [n for n, p in top3])
        facts = engine.facts(pick, make)
        c1, c2, c3 = st.columns(3)
        c1.metric('Severity', facts['severity'])
        c2.metric('Repair time (typical)', '%.1f hours' % facts['repair_median'],
                  'range %.1f to %.1f' % (facts['repair_min'], facts['repair_max']), delta_color='off')
        if facts['cost']:
            c3.metric('Estimated cost', '%d to %d INR' % (facts['cost']['total_min'], facts['cost']['total_max']),
                      '%s car' % facts['cost']['segment'], delta_color='off')
        st.write('**Urgency:** %s' % facts['urgency'])
        st.write('**Suggested action:** %s' % facts['action'])
        st.write('**System:** %s | **Part:** %s | **OBD code:** %s' % (facts['system'], facts['part'], facts['obd']))
        if facts['cost']:
            cost = facts['cost']
            st.table(pd.DataFrame({'INR': [cost['oem_price'], cost['aftermarket_price'], cost['labour']]},
                                  index=['Part (original, OEM)', 'Part (aftermarket)', 'Labour']))
            st.caption('A price reference to help you know what range is normal. It is not a quote. '
                       'The price level comes from our own assumption about the car make.')

        # ----- why -----
        with st.expander('Why this diagnosis?'):
            points, matching = engine.why(x, symptoms, pick)
            st.write('Inputs that pushed this diagnosis up the most (points of the model):')
            for value, name in points:
                st.write('- %s  (%+.2f)' % (name, value))
            if matching:
                for confidence, left_side, count in matching:
                    st.write('Pattern in the data: **%s** led to this diagnosis in %.0f%% of %d records.'
                             % (left_side, 100 * confidence, count))
            else:
                st.write('No single-symptom pattern with enough records matches this diagnosis.')

# =============== Tab 2: quality ===============
with tab_quality:
    models = read_json('results_models.json')
    ev = read_json('results_eval.json')
    follow = read_json('results_followup.json')
    if models is None:
        st.write('Run the notebooks first to make the result files.')
    else:
        st.subheader('Four models on the test vehicles (never seen in training)')
        table = pd.DataFrame(models['models']).set_index('model')
        st.dataframe(table.style.format('{:.3f}'))
        st.caption('Random guess: %.1f%% | always the biggest diagnosis: %.1f%% | %d train rows, %d test rows. '
                   'The std error is about 1.2 points, so small differences are not clear differences.'
                   % (100 * models['baseline_random'], 100 * models['baseline_majority'], models['train_rows'], models['test_rows']))
        st.image(os.path.join(ROOT, 'reports/figures/05_model_comparison.png'))
    if follow:
        st.subheader('Do the follow-up questions help?')
        st.write('Top-1 accuracy: **%.1f%%** with symptoms only, **%.1f%%** after 4 questions chosen by the engine, '
                 'but only **%.1f%%** after 4 random questions.'
                 % (100 * follow['engine_top1'][0], 100 * follow['engine_top1'][4], 100 * follow['random_top1'][4]))
        st.image(os.path.join(ROOT, 'reports/figures/06_followup_engine.png'))
    if ev:
        col1, col2 = st.columns(2)
        col1.subheader('Accuracy for every car system')
        col1.image(os.path.join(ROOT, 'reports/figures/08_accuracy_by_system.png'))
        col2.subheader('Can we trust the probability?')
        col2.image(os.path.join(ROOT, 'reports/figures/08_calibration.png'))

# =============== Tab 3: data ===============
with tab_data:
    df = engine.df
    st.write('**%d records**, 35 diagnoses, 134 different symptoms. The data is synthetic.' % len(df))
    c1, c2 = st.columns(2)
    c1.subheader('Records per car system')
    c1.bar_chart(df['System_Category'].value_counts())
    c2.subheader('Records per fuel type')
    c2.bar_chart(df['Fuel'].value_counts())
    st.subheader('Records per diagnosis')
    st.bar_chart(df['Diagnosis'].value_counts(), horizontal=True)
