const overlayInput = document.getElementById("overlayColor");
const bgOverlay = document.getElementById("bgOverlay");
document.body.classList.add("js");

function hexToRgba(hex, alpha = 0.5) {
    const normalized = hex.replace("#", "");
    const r = Number.parseInt(normalized.slice(0, 2), 16);
    const g = Number.parseInt(normalized.slice(2, 4), 16);
    const b = Number.parseInt(normalized.slice(4, 6), 16);
    return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

if (overlayInput && bgOverlay) {
    const saved = localStorage.getItem("vellocare_overlay");
    if (saved) {
        overlayInput.value = saved;
        bgOverlay.style.background = hexToRgba(saved, 0.52);
    }
    overlayInput.addEventListener("input", (event) => {
        const color = event.target.value;
        bgOverlay.style.background = hexToRgba(color, 0.52);
        localStorage.setItem("vellocare_overlay", color);
    });
}

const cards = document.querySelectorAll(".card");
if ("IntersectionObserver" in window && cards.length > 0) {
    const observer = new IntersectionObserver(
        (entries) => {
            entries.forEach((entry) => {
                if (entry.isIntersecting) {
                    entry.target.classList.add("visible");
                    observer.unobserve(entry.target);
                }
            });
        },
        { threshold: 0.15 }
    );
    cards.forEach((card, index) => {
        card.style.animationDelay = `${index * 70}ms`;
        observer.observe(card);
    });
} else {
    cards.forEach((card) => card.classList.add("visible"));
}

const prefersReducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

if (!prefersReducedMotion) {
    const buttons = document.querySelectorAll(".btn");
    buttons.forEach((btn) => {
        btn.addEventListener("click", (event) => {
            const rect = btn.getBoundingClientRect();
            const ripple = document.createElement("span");
            ripple.className = "btn-ripple";
            ripple.style.left = `${event.clientX - rect.left}px`;
            ripple.style.top = `${event.clientY - rect.top}px`;
            btn.appendChild(ripple);
            setTimeout(() => ripple.remove(), 650);
        });
    });
}

if (!prefersReducedMotion && window.matchMedia("(hover: hover) and (pointer: fine)").matches) {
    cards.forEach((card) => {
        card.addEventListener("mousemove", (event) => {
            const rect = card.getBoundingClientRect();
            const centerX = rect.left + rect.width / 2;
            const centerY = rect.top + rect.height / 2;
            const rotateY = ((event.clientX - centerX) / rect.width) * 4.5;
            const rotateX = ((centerY - event.clientY) / rect.height) * 4.5;
            card.style.transform = `perspective(900px) rotateX(${rotateX}deg) rotateY(${rotateY}deg)`;
        });
        card.addEventListener("mouseleave", () => {
            card.style.transform = "perspective(900px) rotateX(0deg) rotateY(0deg)";
        });
    });
}

function animateCounter(node) {
    const target = Number(node.dataset.counter || "0");
    const decimals = Number(node.dataset.decimals || "0");
    const duration = 900;
    const start = performance.now();
    const from = 0;

    function step(timestamp) {
        const progress = Math.min((timestamp - start) / duration, 1);
        const eased = 1 - Math.pow(1 - progress, 3);
        const value = from + (target - from) * eased;
        node.textContent = decimals > 0 ? value.toFixed(decimals) : Math.round(value).toString();
        if (progress < 1) {
            requestAnimationFrame(step);
        }
    }
    requestAnimationFrame(step);
}

const counters = document.querySelectorAll("[data-counter]");
if (counters.length > 0) {
    counters.forEach((counter) => animateCounter(counter));
}

function clamp(min, val, max) {
    return Math.max(min, Math.min(max, val));
}

function metricLevel(kind, value) {
    if (kind === "bmi") return clamp(8, (value / 40) * 100, 100);
    if (kind === "pulse") return clamp(8, ((value - 40) / 100) * 100, 100);
    if (kind === "bp") return clamp(8, ((value - 80) / 100) * 100, 100);
    if (kind === "stress") return clamp(8, (value / 10) * 100, 100);
    return 60;
}

function metricState(kind, value) {
    if (kind === "bmi") {
        if (value < 18.5 || value >= 25) return value >= 30 ? "risk" : "warn";
        return "good";
    }
    if (kind === "pulse") {
        if (value < 60) return "warn";
        return value > 100 ? "risk" : "good";
    }
    if (kind === "bp") {
        if (value >= 140) return "risk";
        return value < 90 ? "warn" : "good";
    }
    if (kind === "stress") {
        if (value <= 3) return "good";
        return value <= 6 ? "warn" : "risk";
    }
    return "good";
}

const metricCards = document.querySelectorAll(".metric-card");
metricCards.forEach((card, index) => {
    const kind = card.dataset.kind || "";
    const value = Number(card.dataset.value || "0");
    const fill = card.querySelector(".metric-fill");
    if (!fill) return;

    const state = card.dataset.state || metricState(kind, value);
    card.dataset.state = state;

    const level = metricLevel(kind, value);
    setTimeout(() => {
        fill.style.width = `${level}%`;
    }, 120 + index * 90);
});
