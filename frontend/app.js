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

        // Setup Prediction Badge
        const hasDiabetes = resultData.prediction === 1;
        predictionBadge.textContent = resultData.prediction_label;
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
        riskGroup.textContent = resultData.risk_group;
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
    }
});
