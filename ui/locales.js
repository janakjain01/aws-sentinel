const LOCALES = {
    en: {
        // Status
        'status.ok': 'OK',
        'status.suspect': 'Suspect',
        'status.fault': 'Fault',
        'status.offline': 'Offline',
        
        // Root Causes
        'cause.dead': 'DEAD',
        'cause.stuck': 'STUCK',
        'cause.spike': 'SPIKE',
        'cause.drift': 'DRIFT',
        'cause.noise': 'NOISE',
        'cause.inconsistent': 'INCONSISTENT',
        
        // Severities
        'severity.critical': 'Critical',
        'severity.warning': 'Warning',
        'severity.info': 'Info',
        
        // Common Phrases & Headers
        'header.title': 'SkyGuard AI Dashboard',
        'header.map': 'Network Map',
        'header.trends': 'Trend Analytics',
        'header.simulator': 'Fault Simulator',
        
        'label.search': 'Search Station...',
        'label.filter': 'Filter by Status',
        'label.no_faults': 'No faults detected',
        'label.actions': 'Recommended Actions',
        'label.inspect': 'Inspect Sensor',
        'label.calibrate': 'Calibrate Equipment',
        'label.reboot': 'Reboot System'
    },
    hi: {
        // Status
        'status.ok': 'सामान्य',
        'status.suspect': 'संदिग्ध',
        'status.fault': 'दोष',
        'status.offline': 'ऑफ़लाइन',
        
        // Root Causes
        'cause.dead': 'मृत',
        'cause.stuck': 'अटका',
        'cause.spike': 'स्पाइक',
        'cause.drift': 'बहाव',
        'cause.noise': 'शोर',
        'cause.inconsistent': 'असंगत',
        
        // Severities
        'severity.critical': 'गंभीर',
        'severity.warning': 'चेतावनी',
        'severity.info': 'सूचना',
        
        // Common Phrases & Headers
        'header.title': 'स्काईगार्ड एआई डैशबोर्ड',
        'header.map': 'नेटवर्क मैप',
        'header.trends': 'ट्रेंड एनालिटिक्स',
        'header.simulator': 'फॉल्ट सिम्युलेटर',
        
        'label.search': 'स्टेशन खोजें...',
        'label.filter': 'स्थिति द्वारा फ़िल्टर करें',
        'label.no_faults': 'कोई दोष नहीं मिला',
        'label.actions': 'अनुशंसित कार्रवाइयां',
        'label.inspect': 'सेंसर का निरीक्षण करें',
        'label.calibrate': 'उपकरण कैलिब्रेट करें',
        'label.reboot': 'सिस्टम रीबूट करें'
    }
};

let currentLocale = 'en';

function setLocale(lang) {
    if (!LOCALES[lang]) return;
    currentLocale = lang;
    
    // Update all elements with data-i18n attribute
    document.querySelectorAll('[data-i18n]').forEach(el => {
        const key = el.getAttribute('data-i18n');
        if (LOCALES[lang][key]) {
            // Handle placeholders if it's an input
            if (el.tagName === 'INPUT' && el.hasAttribute('placeholder')) {
                el.placeholder = LOCALES[lang][key];
            } else {
                el.innerText = LOCALES[lang][key];
            }
        }
    });
    
    // Update toggle button text if exists
    const btn = document.getElementById('lang-toggle-btn');
    if (btn) {
        btn.innerText = lang === 'en' ? 'हिंदी' : 'English';
    }
    
    // Dispatch custom event for charts or dynamic components to re-render
    window.dispatchEvent(new CustomEvent('localeChanged', { detail: { lang } }));
}

function toggleLocale() {
    const newLang = currentLocale === 'en' ? 'hi' : 'en';
    setLocale(newLang);
}

// Initialize on load
document.addEventListener('DOMContentLoaded', () => {
    setLocale(currentLocale);
});
