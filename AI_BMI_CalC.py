
import streamlit as st
from openai import OpenAI, APIConnectionError, APIStatusError
from openai import AuthenticationError, RateLimitError

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AI BMI Calculator",
    page_icon="⚖️",
    layout="centered"
)

st.title("⚖️ AI-Powered BMI Calculator")
st.subheader("Powered by NVIDIA Nemotron AI")

st.write(
    "Calculate your BMI and receive AI-powered "
    "health and lifestyle suggestions."
)

# ==========================================
# 2. LOAD NVIDIA API KEY
# ==========================================

try:
    NVIDIA_API_KEY = st.secrets["NVIDIA_API_KEY"]

except Exception:
    st.error(
        "NVIDIA API key not found. "
        "Check .streamlit/secrets.toml"
    )
    st.stop()

# ==========================================
# 3. CONNECT TO NVIDIA
# ==========================================

client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=NVIDIA_API_KEY,
    timeout=90.0,
    max_retries=2
)

MODEL = "nvidia/nemotron-3.5-lightning-30b-a3b"

# ==========================================
# 4. SESSION STATE
# ==========================================

if "bmi" not in st.session_state:
    st.session_state.bmi = None

if "category" not in st.session_state:
    st.session_state.category = None

if "ai_result" not in st.session_state:
    st.session_state.ai_result = None

# ==========================================
# 5. API CONNECTION TEST
# ==========================================

with st.expander("NVIDIA API Connection Test"):

    if st.button("Test NVIDIA API Connection"):

        try:
            with st.spinner("Connecting to NVIDIA..."):

                test_response = client.chat.completions.create(
                    model=MODEL,
                    messages=[
                        {
                            "role": "user",
                            "content": "Reply with exactly: NVIDIA API Connected Successfully"
                        }
                    ],
                    max_tokens=50,
                    temperature=0,
                    stream=False,
                    extra_body={
                        "chat_template_kwargs": {
                            "enable_thinking": False
                        }
                    }
                )

                answer = test_response.choices[0].message.content

                if answer:
                    st.success("NVIDIA API connection successful!")
                    st.write(answer)
                else:
                    st.warning("API responded but returned empty content.")

        except AuthenticationError:
            st.error("Authentication failed. Check your NVIDIA API key.")

        except RateLimitError as e:
            st.error(f"NVIDIA rate limit or quota issue: {e}")

        except APIConnectionError as e:
            st.error(f"Connection error: {e}")

        except APIStatusError as e:
            st.error(f"NVIDIA API error ({e.status_code}): {e.message}")

        except Exception as e:
            st.error(f"Unexpected error: {e}")

# ==========================================
# 6. USER INPUT
# ==========================================

st.divider()
st.header("Enter Your Details")

col1, col2 = st.columns(2)

with col1:
    weight = st.number_input(
        "Weight (kg)",
        min_value=1.0,
        max_value=300.0,
        value=65.0,
        step=0.5
    )

with col2:
    height = st.number_input(
        "Height (cm)",
        min_value=50.0,
        max_value=250.0,
        value=170.0,
        step=0.5
    )

age = st.number_input(
    "Age (years)",
    min_value=2,
    max_value=120,
    value=25
)

# ==========================================
# 7. BMI CALCULATION
# ==========================================

if st.button("Calculate My BMI", type="primary"):

    height_m = height / 100

    bmi = weight / (height_m ** 2)

    if age < 20:
        category = "Age-specific assessment required"

    elif bmi < 18.5:
        category = "Underweight"

    elif bmi < 25:
        category = "Normal weight"

    elif bmi < 30:
        category = "Overweight"

    else:
        category = "Obesity"

    # Save results permanently across reruns
    st.session_state.bmi = bmi
    st.session_state.category = category
    st.session_state.ai_result = None
    st.session_state.age = age
    st.session_state.weight = weight
    st.session_state.height = height

# ==========================================
# 8. DISPLAY BMI RESULTS
# ==========================================

if st.session_state.bmi is not None:

    bmi = st.session_state.bmi
    category = st.session_state.category

    st.divider()
    st.header("Your BMI Results")

    st.metric(
        "Your BMI",
        f"{bmi:.2f}"
    )

    if age < 20:
        st.warning(
            "Children and teenagers require age- and "
            "sex-specific BMI growth charts."
        )

    elif category == "Underweight":
        st.warning(category)

    elif category == "Normal weight":
        st.success(category)

    else:
        st.warning(category)

    # ======================================
    # 9. NVIDIA AI ANALYSIS
    # ======================================

    st.divider()
    st.header("🤖 AI Health Suggestions")

    if st.button("Generate AI Suggestions", type="primary"):

        try:
            with st.spinner(
                "NVIDIA Nemotron is generating your suggestions..."
            ):

                response = client.chat.completions.create(

                    model=MODEL,

                    messages=[
                        {
                            "role": "system",
                            "content": """
You are a responsible AI health and wellness assistant.

Analyse the user's BMI information and provide a
clear, helpful and educational response.

Include these sections:

1. BMI Interpretation
2. Meaning of the BMI Category
3. General Health Considerations
4. Healthy Food and Nutrition Suggestions
5. Physical Activity Recommendations
6. Daily Lifestyle Improvements
7. Final Health Advice

Instructions:

- Use simple, understandable English.
- Make suggestions relevant to the provided age,
  height, weight and BMI.
- Never diagnose a medical condition.
- Do not prescribe medicines or supplements.
- Do not recommend crash diets or extreme exercise.
- BMI alone cannot determine overall health.
- For people under 20, explain that age-specific
  growth charts are necessary instead of adult BMI
  categories.
- Encourage professional medical advice when appropriate.
- Use headings and bullet points.
"""
                        },

                        {
                            "role": "user",
                            "content": f"""
Please analyse these details:

Age: {st.session_state.age} years
Weight: {st.session_state.weight} kg
Height: {st.session_state.height} cm
BMI: {bmi:.2f}
Category: {category}

Generate practical health and lifestyle suggestions.
"""
                        }
                    ],

                    temperature=0.4,
                    max_tokens=1500,
                    stream=False,

                    extra_body={
                        "chat_template_kwargs": {
                            "enable_thinking": False
                        }
                    }
                )

                ai_result = response.choices[0].message.content

                if ai_result and ai_result.strip():

                    st.session_state.ai_result = ai_result

                else:
                    st.error(
                        "NVIDIA returned an empty response. "
                        "Please try again."
                    )

        except AuthenticationError:
            st.error(
                "Invalid NVIDIA API key. "
                "Please check your secrets.toml file."
            )

        except RateLimitError as e:
            st.error(
                f"NVIDIA API rate limit or quota exceeded: {e}"
            )

        except APIConnectionError as e:
            st.error(
                f"Unable to connect to NVIDIA API: {e}"
            )

        except APIStatusError as e:
            st.error(
                f"NVIDIA API returned HTTP {e.status_code}: {e.message}"
            )

        except Exception as e:
            st.error(f"Unexpected error: {e}")

    # Display saved AI response
    if st.session_state.ai_result:

        st.success("AI Analysis Generated Successfully!")

        st.markdown(st.session_state.ai_result)

# ==========================================
# 10. BMI REFERENCE
# ==========================================

st.divider()

st.subheader("Standard Adult BMI Reference")

st.markdown("""
| BMI Range | Category |
|---|---|
| Below 18.5 | Underweight |
| 18.5–24.9 | Normal weight |
| 25–29.9 | Overweight |
| 30 or above | Obesity |
""")

st.caption(
    "BMI is a screening tool and not a medical diagnosis."
)

st.caption(
    "AI Engine: NVIDIA Nemotron 3.5 Lightning"
)

