const exerciseMap = {
    "Deep breathing": "Sit straight. Inhale for 4 seconds, hold 4, exhale 6. Repeat calmly.",
    "Neck stretching": "Lower shoulders. Tilt your head left-right gently. Hold each side for 10 seconds.",
    "Eye relaxation": "Look 20 feet away for 20 seconds. Blink slowly and relax your eye muscles.",
};

const startBtn = document.getElementById("startExerciseBtn");
const typeSelect = document.getElementById("exerciseType");
const timeSelect = document.getElementById("exerciseTime");
const stepsNode = document.getElementById("exerciseSteps");
const barNode = document.getElementById("exerciseBar");
const countdownNode = document.getElementById("exerciseCountdown");

if (startBtn) {
    startBtn.addEventListener("click", () => {
        const exercise = typeSelect.value;
        const totalSeconds = Number(timeSelect.value);
        stepsNode.textContent = exerciseMap[exercise];
        let remaining = totalSeconds;

        const timer = setInterval(() => {
            remaining -= 1;
            const completed = totalSeconds - remaining;
            const width = Math.max((completed / totalSeconds) * 100, 0);
            barNode.style.width = `${width}%`;
            countdownNode.textContent = `${remaining}s remaining`;

            if (remaining <= 0) {
                clearInterval(timer);
                barNode.style.width = "100%";
                countdownNode.textContent = "Completed. Great work!";
            }
        }, 1000);
    });
}
