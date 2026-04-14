const rawData = window.PROGRESS_DATA || [];
const labels = rawData.map((item) => new Date(item.created_at).toLocaleDateString());
const bmiData = rawData.map((item) => Number(item.bmi));
const pulseData = rawData.map((item) => Number(item.pulse));
const stressData = rawData.map((item) => Number(item.stress_level));

function buildChart(id, label, color, points) {
    const node = document.getElementById(id);
    if (!node) return;
    new Chart(node, {
        type: "line",
        data: {
            labels,
            datasets: [
                {
                    label,
                    data: points,
                    borderColor: color,
                    backgroundColor: `${color}44`,
                    fill: true,
                    tension: 0.35,
                },
            ],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: true },
            },
        },
    });
}

buildChart("bmiChart", "BMI", "#1f8aa9", bmiData);
buildChart("pulseChart", "Pulse", "#22a57f", pulseData);
buildChart("stressChart", "Stress Level", "#ce6f3f", stressData);
