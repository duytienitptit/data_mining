document.addEventListener('DOMContentLoaded', () => {
    const form = document.getElementById('prediction-form');
    const submitBtn = document.getElementById('submit-btn');
    const btnText = submitBtn.querySelector('span');
    const loader = submitBtn.querySelector('.loader');
    
    const resultContainer = document.getElementById('result-container');
    const emptyState = document.querySelector('.empty-state');
    const resultContent = document.querySelector('.result-content');
    const resetBtn = document.getElementById('reset-btn');

    // Result Elements
    const predictionBadge = document.getElementById('prediction-badge');
    const probabilityValue = document.getElementById('probability-value');
    const probabilityRing = document.getElementById('probability-ring');
    const riskCard = document.getElementById('risk-card');
    const riskGroup = document.getElementById('risk-group');
    const riskBar = document.getElementById('risk-bar');

    // ─── Sample Test Cases ──────────────────────────────────────
    const sampleCases = {
        healthy: {
            age: 30, bmi: 22, gender: 'M', ethnicity: 'Asian',
            icu_type: 'MICU', icu_stay_type: 'admit',
            hospital_admit_source: 'Emergency Room',
            icu_admit_source: 'Floor',
            d1_glucose_max: 95, glucose_apache: 90,
            h1_glucose_max: 92, h1_glucose_min: 85,
            d1_heartrate_max: 78, d1_sysbp_max: 118
        },
        medium: {
            age: 55, bmi: 28.5, gender: 'M', ethnicity: 'Caucasian',
            icu_type: 'CCU-CTICU', icu_stay_type: 'admit',
            hospital_admit_source: 'Emergency Department',
            icu_admit_source: 'Accident & Emergency',
            d1_glucose_max: 175, glucose_apache: 160,
            h1_glucose_max: 165, h1_glucose_min: 135,
            d1_heartrate_max: 100, d1_sysbp_max: 150
        },
        high: {
            age: 65, bmi: 35, gender: 'F', ethnicity: 'Caucasian',
            icu_type: 'MICU', icu_stay_type: 'readmit',
            hospital_admit_source: 'Emergency Department',
            icu_admit_source: 'Accident & Emergency',
            d1_glucose_max: 320, glucose_apache: 290,
            h1_glucose_max: 310, h1_glucose_min: 260,
            d1_heartrate_max: 120, d1_sysbp_max: 170
        },
        edge: {
            age: 25, bmi: 18.5, gender: 'M', ethnicity: 'Asian',
            icu_type: 'MICU', icu_stay_type: 'admit',
            hospital_admit_source: 'Emergency Room',
            icu_admit_source: 'Floor',
            d1_glucose_max: 350, glucose_apache: 310,
            h1_glucose_max: 340, h1_glucose_min: 290,
            d1_heartrate_max: 110, d1_sysbp_max: 130
        }
    };

    // Sample case button handlers
    document.querySelectorAll('.sample-btn').forEach(btn => {
        btn.addEventListener('click', () => {
            const caseKey = btn.dataset.case;
            const data = sampleCases[caseKey];
            if (!data) return;

            // Highlight active button
            document.querySelectorAll('.sample-btn').forEach(b => b.classList.remove('active'));
            btn.classList.add('active');

            // Fill form fields
            Object.entries(data).forEach(([key, value]) => {
                const el = form.querySelector(`[name="${key}"]`);
                if (el) {
                    el.value = value;
                    // Trigger change event for select elements
                    if (el.tagName === 'SELECT') {
                        el.dispatchEvent(new Event('change'));
                    }
                }
            });

            // Scroll to form
            form.scrollIntoView({ behavior: 'smooth', block: 'start' });
        });
    });

    form.addEventListener('submit', async (e) => {
        e.preventDefault();

        // 1. Gather form data
        const formData = new FormData(form);
        const patientData = {};

        for (let [key, value] of formData.entries()) {
            if (value.trim() !== '') {
                // Try to parse numbers
                const numValue = Number(value);
                patientData[key] = isNaN(numValue) || value === '' ? value : numValue;
            }
        }

        const payload = {
            patient_data: patientData
        };

        // 2. Set loading state
        setLoading(true);

        try {
            // 3. API Call
            const response = await fetch('http://127.0.0.1:8000/api/v1/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify(payload)
            });

            if (!response.ok) {
                const err = await response.json();
                throw new Error(err.detail || 'Failed to analyze data');
            }

            const data = await response.json();
            
            // 4. Update UI with result
            showResult(data.data);

        } catch (error) {
            console.error('Prediction error:', error);
            alert(`Error: ${error.message}`);
        } finally {
            setLoading(false);
        }
    });

    resetBtn.addEventListener('click', () => {
        form.reset();
        hideResult();
        // Scroll to top
        window.scrollTo({ top: 0, behavior: 'smooth' });
    });

    function setLoading(isLoading) {
        submitBtn.disabled = isLoading;
        if (isLoading) {
            btnText.classList.add('hidden');
            loader.classList.remove('hidden');
        } else {
            btnText.classList.remove('hidden');
            loader.classList.add('hidden');
        }
    }

    function showResult(resultData) {
        // Remove empty state
        resultContainer.classList.remove('empty');
        emptyState.classList.add('hidden');
        resultContent.classList.remove('hidden');

        // Reset feedback state on new prediction
        resetFeedback();

        // Store last prediction data for feedback
        window._lastPrediction = resultData;

        // Setup Prediction Badge
        const hasDiabetes = resultData.prediction === 1;
        const labelMap = { 'Diabetes': 'Tiểu đường', 'No Diabetes': 'Không tiểu đường' };
        predictionBadge.textContent = labelMap[resultData.prediction_label] || resultData.prediction_label;
        predictionBadge.className = `badge ${hasDiabetes ? 'positive' : 'negative'}`;

        // Setup Probability Ring
        const probPercentage = Math.round(resultData.probability * 100);
        
        // Animate circular progress
        let currentProgress = 0;
        const targetProgress = probPercentage;
        
        // Define color based on risk
        let color = '#10b981'; // Green (Low)
        if (resultData.risk_group === 'Medium') color = '#f59e0b'; // Yellow
        if (resultData.risk_group === 'High') color = '#ef4444'; // Red

        const interval = setInterval(() => {
            currentProgress++;
            probabilityValue.textContent = `${currentProgress}%`;
            probabilityRing.style.background = `conic-gradient(${color} ${currentProgress * 3.6}deg, rgba(255,255,255,0.1) 0deg)`;
            
            if (currentProgress >= targetProgress) {
                clearInterval(interval);
            }
            if (targetProgress === 0) {
                probabilityValue.textContent = `0%`;
                clearInterval(interval);
            }
        }, 15);

        // Setup Risk Card
        const riskMap = { 'Low': 'Thấp', 'Medium': 'Trung bình', 'High': 'Cao' };
        riskGroup.textContent = riskMap[resultData.risk_group] || resultData.risk_group;
        riskCard.className = `risk-card ${resultData.risk_group.toLowerCase()}`;
        
        // Animate risk bar
        setTimeout(() => {
            riskBar.style.width = `${probPercentage}%`;
        }, 100);

        // Scroll to results on mobile
        if (window.innerWidth <= 900) {
            resultContainer.scrollIntoView({ behavior: 'smooth', block: 'start' });
        }
    }

    function hideResult() {
        resultContainer.classList.add('empty');
        emptyState.classList.remove('hidden');
        resultContent.classList.add('hidden');
        
        // Reset animations
        probabilityRing.style.background = `conic-gradient(var(--accent-primary) 0deg, rgba(255,255,255,0.1) 0deg)`;
        probabilityValue.textContent = '0%';
        riskBar.style.width = '0%';

        // Reset feedback
        resetFeedback();
    }

    // ─── Feedback System ────────────────────────────────────────
    const feedbackSection = document.getElementById('feedback-section');
    const feedbackForm = document.getElementById('feedback-form');
    const feedbackThanks = document.getElementById('feedback-thanks');
    const btnCorrect = document.getElementById('btn-correct');
    const btnIncorrect = document.getElementById('btn-incorrect');
    const btnSubmitFeedback = document.getElementById('btn-submit-feedback');
    const feedbackComment = document.getElementById('feedback-comment');
    const feedbackCorrectLabel = document.getElementById('feedback-correct-label');

    btnCorrect.addEventListener('click', () => {
        btnCorrect.classList.add('selected');
        btnIncorrect.classList.remove('selected');
        feedbackForm.classList.add('hidden');
        feedbackThanks.classList.remove('hidden');
        feedbackThanks.querySelector('p').textContent = '✅ Cảm ơn phản hồi! Model dự đoán chính xác.';

        // Log positive feedback
        console.log('Feedback: CORRECT', window._lastPrediction);
    });

    btnIncorrect.addEventListener('click', () => {
        btnIncorrect.classList.add('selected');
        btnCorrect.classList.remove('selected');
        feedbackForm.classList.remove('hidden');
        feedbackThanks.classList.add('hidden');
    });

    btnSubmitFeedback.addEventListener('click', async () => {
        const comment = feedbackComment.value.trim();
        const correctLabel = feedbackCorrectLabel.value;

        if (!correctLabel) {
            alert('Vui lòng chọn kết quả đúng!');
            return;
        }

        const feedbackData = {
            prediction: window._lastPrediction,
            correct_label: correctLabel,
            comment: comment,
            timestamp: new Date().toISOString()
        };

        // Log to console (in production, would send to API)
        console.log('📤 Feedback submitted:', feedbackData);

        // Try to send to API (gracefully handle if endpoint doesn't exist yet)
        try {
            await fetch('http://127.0.0.1:8000/api/v1/feedback', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(feedbackData)
            });
        } catch (e) {
            // Silently ignore if endpoint doesn't exist — feedback still logged to console
            console.log('(Feedback API not available yet — logged to console)');
        }

        // Show thank you
        feedbackForm.classList.add('hidden');
        feedbackThanks.classList.remove('hidden');
        feedbackThanks.querySelector('p').textContent = '✅ Cảm ơn phản hồi! Dữ liệu sẽ được sử dụng để cải thiện mô hình.';
    });

    function resetFeedback() {
        if (feedbackForm) feedbackForm.classList.add('hidden');
        if (feedbackThanks) feedbackThanks.classList.add('hidden');
        if (btnCorrect) btnCorrect.classList.remove('selected');
        if (btnIncorrect) btnIncorrect.classList.remove('selected');
        if (feedbackComment) feedbackComment.value = '';
        if (feedbackCorrectLabel) feedbackCorrectLabel.selectedIndex = 0;
    }
});
