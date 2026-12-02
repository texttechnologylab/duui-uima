"""Faker provider for Arabic personal names written in Latin script.

Spellings from Bayanat Labs' Arabic–Latin Name Variants v0.1.0 (CC0 1.0,
derived from Wikidata), revision ceb1906e957768dbd36f21bf53ec8230eaebaaf3.
https://huggingface.co/datasets/Bayanat-Labs/arabic-latin-name-variants

Selected from two-part English labels for people in the Arab-world shard.
Each name part aligns with an Arabic entry in Faker's ar_AA given-name or
surname list. The lists use the top 256 given-name spellings (at least five
distinct people) and surnames attested for at least three distinct people.
"""

from faker.providers.person import Provider


class ArabicLatinNameProvider(Provider):
    first_names = (
        'Abbas', 'Abdallah', 'Abdelatif', 'Abdelaziz', 'Abdelghani', 'Abdelhak', 'Abdelhakim',
        'Abdelhalim', 'Abdelilah', 'Abdelkader', 'Abdelkrim', 'Abdellah', 'Abdellatif',
        'Abdelmajid', 'Abdelrahman', 'Abderrahim', 'Abderrahmane', 'Abderrazak', 'Abdeslam',
        'Abdessamad', 'Abdulaziz', 'Abdulla', 'Abdullah', 'Abdulrahman', 'Abdurahman', 'Adel',
        'Adil', 'Adnan', 'Ahlam', 'Ahmad', 'Ahmed', 'Alaa', 'Ali', 'Aly', 'Amar', 'Amer', 'Ammar',
        'Amr', 'Atef', 'Aziz', 'Azzedine', 'Aḥmad', 'Djamel', 'Emad', 'Eman', 'Essam', 'Fadel',
        'Fadi', 'Fahad', 'Fahd', 'Faisal', 'Faisel', 'Faouzi', 'Fares', 'Farouk', 'Farès', 'Fathi',
        'Fawaz', 'Fawzi', 'Fayçal', 'Feras', 'Fethi', 'Fouad', 'Fuad', 'Galal', 'Gamal', 'Ghassan',
        'Ghazi', 'Hadi', 'Haidar', 'Haitham', 'Hakim', 'Hamdi', 'Hamdy', 'Hamed', 'Hamid', 'Hamza',
        'Hana', 'Hani', 'Hany', 'Hasan', 'Hashem', 'Hashim', 'Hassan', 'Hatem', 'Hayat', 'Haytham',
        'Hazem', 'Hind', 'Hocine', 'Hoda', 'Hossam', 'Houcine', 'Houda', 'Huda', 'Hussain',
        'Hussein', 'Imad', 'Iman', 'Imane', 'Imed', 'Issam', 'Jalal', 'Jamal', 'Jamel', 'Jamil',
        'Jamila', 'Jassem', 'Jihad', 'Joseph', 'Kamal', 'Kamel', 'Kamil', 'Karim', 'Khaled',
        'Khalid', 'Khalifa', 'Khalil', 'Lina', 'Lotfi', 'Mahdi', 'Maher', 'Mahmood', 'Mahmoud',
        'Mahmud', 'Majdi', 'Majed', 'Malek', 'Mamdouh', 'Mansour', 'Mariam', 'Marouane', 'Marwan',
        'Maryam', 'Maya', 'Mazen', 'Maḥmūd', 'Mehdi', 'Meriem', 'Moataz', 'Moez', 'Mohamad',
        'Mohamed', 'Mohammad', 'Mohammed', 'Mohsen', 'Mokhtar', 'Mostafa', 'Mounir', 'Mourad',
        'Moussa', 'Moustafa', 'Moustapha', 'Muhammad', 'Muhannad', 'Musa', 'Mustafa', 'Mustapha',
        'Muḥammad', 'Nabil', 'Nader', 'Nadia', 'Nadim', 'Naim', 'Naji', 'Najib', 'Nasser', 'Nawaf',
        'Nawal', 'Nizar', 'Noor', 'Nour', 'Noureddine', 'Omar', 'Othman', 'Rabah', 'Rachid',
        'Raed', 'Rafik', 'Rami', 'Ramy', 'Ramzi', 'Raouf', 'Rashed', 'Rashid', 'Rayan', 'Redouane',
        'Reem', 'Rima', 'Saad', 'Sabah', 'Saber', 'Sabri', 'Saeed', 'Said', 'Salah', 'Saleh',
        'Salem', 'Salim', 'Salman', 'Sameh', 'Samer', 'Sami', 'Samir', 'Saoud', 'Saïd', 'Selim',
        'Shadi', 'Sherif', 'Slaheddine', 'Slim', 'Slimane', 'Sofiane', 'Soufiane', 'Suhail',
        'Sulaiman', 'Suleiman', 'Sultan', 'Taha', 'Tahar', 'Taher', 'Talaat', 'Talal', 'Tamer',
        'Taoufik', 'Tarek', 'Tareq', 'Tarik', 'Tariq', 'Tawfiq', 'Wael', 'Wafa', 'Wajdi', 'Waleed',
        'Walid', 'Wassim', 'Wissam', 'Yahia', 'Yahya', 'Yara', 'Yasmine', 'Yasser', 'Youcef',
        'Younes', 'Yousef', 'Youssef', 'Yusuf', 'Zahra', 'Zaid', 'Zakaria', 'Zaki', 'Ziad', 'Zied',
        'Ziyad', 'Zouhair', 'Zuhair',
    )
    last_names = (
        'Abdo', 'Abdou', 'Abdul-Latif', 'Abdullatif', 'Abid', 'Adwan', 'Afifi', 'Al-Ansari',
        'Al-Khaldi', 'Al-Khalidi', 'Al-Najar', 'Al-Najjar', 'Al-Obaid', 'Al-Saleem', 'Alami',
        'Alasaly', 'Alnajjar', 'Alyan', 'Ansari', 'Aref', 'Arif', 'Arnaout', 'Baalbaki',
        'Baghdadi', 'Bitar', 'Boukhari', 'Chami', 'Charaf', 'Dajani', 'Daoudi', 'Darwich',
        'Darwish', 'Ebeid', 'El-Naggar', 'Emam', 'Gaafar', 'Ghoneim', 'Gouda', 'Halawani', 'Harb',
        'Hegazi', 'Hegazy', 'Hejazi', 'Hijazi', 'Imam', 'Jaafar', 'Jafar', 'Kamal', 'Kamel',
        'Khaldi', 'Khalfaoui', 'Khalidi', 'Kotb', 'Larnaout', 'Limam', 'Maatouk', 'Maghrabi',
        'Mamlouk', 'Metwalli', 'Metwally', 'Moghrabi', 'Morad', 'Mourad', 'Mrad', 'Mufti', 'Murad',
        'Murād', 'Muzaffar', 'Nagib', 'Naguib', 'Najar', 'Najeeb', 'Najem', 'Najib', 'Najim',
        'Najjar', 'Najm', 'Nashashibi', 'Negm', 'Nemer', 'Nijim', 'Nimr', 'Noureddine',
        'Nusseibeh', 'Obaid', 'Obeid', 'Qabbani', 'Qahtan', 'Qutb', 'Sahli', 'Saleem', 'Salim',
        'Selim', 'Seyam', 'Sharaf', 'Shihabi', 'Siam', 'Slim', 'Taha', 'Tamim', 'Trabelsi',
        'Wahba', 'Wahbah', 'Wehbe', 'Zahran',
    )
