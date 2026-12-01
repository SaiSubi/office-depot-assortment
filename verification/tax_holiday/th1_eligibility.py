"""th1: classify every comp product by sales-tax-holiday eligibility.

Rules (official sources, see README table in the report):
  TX back-to-school (Comptroller 98-490): listed school supplies < $100, backpacks
     (incl. messenger / wheeled) < $100, lunch boxes, calculators, copy/colored paper,
     index cards, pencil sharpeners, chalk.  Computers, software, computer bags: taxable.
  FL back-to-school (DOR TIP 25A01-08 / 26A01-11): statutory school-supply list <= $50
     (pens, pencils, erasers, crayons, notebooks, filler paper, legal pads, binders,
     lunch boxes, construction paper, markers, folders, poster board, composition books,
     scissors, cellophane tape, glue, rulers, staplers & staples, protractors, compasses);
     printer/computer/copy paper, correction, index cards NOT listed -> taxable.
     Bags/backpacks/handbags <= $100 (not briefcases, computer bags).
     Personal computers & accessories <= $1,500 for non-commercial use (laptops, desktops,
     tablets, calculators, monitors, mice/keyboards, printers, ink/printer cartridges,
     storage, headphones, webcams, routers/modems, cables, nonrecreational software).
     Learning aids/flash cards <= $30.
  TX emergency-preparation (98-1017): AAA/AA/C/D/6V/9V batteries, flashlights/lanterns,
     first-aid kits, mobile-phone batteries & chargers, smoke/CO detectors < $75.
  FL permanent exemption from 2025-08-01 (TIP 25A01-05): AA/AAA/C/D/6V/9V batteries,
     smoke/CO alarms, fire extinguishers.
Price caps are applied to the product's national median price (prices are ~national).
"""
import pandas as pd, numpy as np, os, re
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
OUT = os.path.join(os.path.dirname(__file__), 'output')
p = pd.read_csv(f'{ROOT}/analysis/data/products_comp.csv')
p['sub3'] = p.subsegment.str.split(' > ').str[-1]
price = p.median_price_usd
ss = p.subsegment

def S(*names):
    return ss.isin(names)

# ---------- back-to-school building blocks ----------
core_list = S(  # on BOTH the TX list and the FL statutory list
    'Office Supplies > Writing Supplies > Pens', 'Office Supplies > Writing Supplies > Pencils',
    'Office Supplies > Writing Supplies > Markers', 'Office Supplies > Writing Supplies > Erasers',
    'Art Supplies > Coloring & Drawing > Crayons', 'Art Supplies > Coloring & Drawing > Colored Pencils',
    'Art Supplies > Coloring & Drawing > Art Markers', 'Art Supplies > Coloring & Drawing > Art Pencils & Pens',
    'Office Supplies > Binders & Accessories > Binders', 'Office Supplies > Binders & Accessories > Specialty Binders',
    'Office Supplies > Filing & Folders > File Folders', 'Office Supplies > Filing & Folders > Pocket Folders',
    'Office Supplies > Filing & Folders > Expanding File Folders',
    'Paper > Notebooks & Pads > Spiral & Wireless Notebooks', 'Paper > Notebooks & Pads > Composition Books',
    'Paper > Notebooks & Pads > Writing Pads', 'Paper > Filler & Graph Paper > Filler Paper',
    'Paper > Filler & Graph Paper > Graph Paper', 'Art Supplies > Art & Craft Paper > Construction Paper',
    'Paper > Art & Craft Paper > Construction Paper', 'Office Supplies > Presentation Boards > Project & Display Boards',
    'Office Supplies > Tape & Adhesives > Glue', 'Office Supplies > Tape & Adhesives > Office Tape',
    'Office Supplies > Basic Supplies > Scissors', 'Office Supplies > Basic Supplies > Rulers, Yardsticks & Tape Measures',
    'Office Supplies > Drafting > Protractors', 'Office Supplies > Drafting > Classroom Compasses',
    'Office Supplies > Bags & Luggage > Lunch Bags', 'School Supplies > Writing > Pens',
    'School Supplies > Notebooks & Paper > Handwriting Paper')
bags = S('Office Supplies > Bags & Luggage > Backpacks', 'Office Supplies > Bags & Luggage > Messenger Bags')
calc = S('Electronics > Office Equipment > Calculators')
tx_list_only = S(  # TX list, not on FL statutory list (FL TIP: copy/printer paper taxable)
    'Paper > Copy & Printer Paper > Copy & Multipurpose Paper', 'Paper > Copy & Printer Paper > Colored Paper',
    'Paper > Index Cards > Index Cards', 'Office Supplies > Writing Supplies > Pencil Sharpeners',
    'Art Supplies > Coloring & Drawing > Chalk')
fl_list_only = S('Office Supplies > Basic Supplies > Staplers & Staples')
fl_tech_sub = S(
    'Computers & Accessories > Laptop Computers > PC Laptops', 'Computers & Accessories > Laptop Computers > 2-In-1 Laptops',
    'Computers & Accessories > Laptop Computers > Chromebooks', 'Computers & Accessories > Laptop Computers > Business Laptops',
    'Computers & Accessories > Laptop Computers > Gaming Laptops',
    'Computers & Accessories > Desktop Computers > Computer Towers', 'Computers & Accessories > Desktop Computers > Mini PCs',
    'Computers & Accessories > Desktop Computers > All-In-One Computers', 'Computers & Accessories > Desktop Computers > Business Desktops',
    'Computers & Accessories > Desktop Computers > Refurbished Desktops',
    'Computers & Accessories > Tablets & Accessories > Tablets',
    'Computers & Accessories > Monitors & Accessories > Computer Monitors', 'Computers & Accessories > Monitors & Accessories > Gaming Monitors',
    'Computers & Accessories > Computer Accessories > Mice & Keyboards', 'Computers & Accessories > Computer Accessories > Webcams',
    'Computers & Accessories > Computer Accessories > Computer Speakers & Headsets',
    'Computers & Accessories > Data Storage & Media > Hard Drives', 'Computers & Accessories > Data Storage & Media > USB Flash Drives',
    'Computers & Accessories > Data Storage & Media > Media', 'Computers & Accessories > Data Storage & Media > CD & DVD Drives',
    'Computers & Accessories > Printers > Inkjet Printers', 'Computers & Accessories > Printers > Laser Printers',
    'Computers & Accessories > Printers > Supertank Printers', 'Computers & Accessories > Printers > LED Printers',
    'Computers & Accessories > Printers > All-In-One Printers',
    'Electronics > Audio > Headphones', 'Electronics > Networking & Cables > Cables',
    'Electronics > Networking & Cables > Wireless Networking', 'Electronics > Networking & Cables > Wired Adapters & Routers',
    'Electronics > Networking & Cables > Modems', 'Electronics > Networking & Cables > Network Switches & Hubs',
    'Electronics > Networking & Cables > USB Hubs, Adapters & Switches', 'Electronics > Office Equipment > Scanners & Accessories',
    'Computers & Accessories > Software > Antivirus, Security & Utilities Software', 'Computers & Accessories > Software > Finance & Legal Software',
    'Computers & Accessories > Software > Business Software', 'Computers & Accessories > Software > Editing Software',
    'Computers & Accessories > Software > Education Software', 'Computers & Accessories > Software > Graphic Design Software')
ink = S('Computers & Accessories > Ink & Toner > Ink & Toner')
bts_inelig = S(  # back-to-school-ish but taxable in both states
    'Office Supplies > Calendars & Planners > Planners', 'Office Supplies > Sticky Notes & Flags > Sticky Notes',
    'Office Supplies > Sticky Notes & Flags > Sticky Flags', 'Office Supplies > Sticky Notes & Flags > Sticky Tabs',
    'Office Supplies > Writing Supplies > Correction Fluid & Tape', 'Office Supplies > Binders & Accessories > Dividers & Tabs',
    'Office Supplies > Binders & Accessories > Sheet Protectors', 'Office Supplies > Binders & Accessories > Binder Accessories',
    'Office Supplies > Binders & Accessories > Report Covers & Portfolios', 'Office Supplies > Binders & Accessories > Clipboards',
    'Office Supplies > Basic Supplies > Paper Clips, Binder Clips & Fasteners', 'School Supplies > Teacher Supplies > Classroom Decorations',
    'School Supplies > Teacher Supplies > Bulletin Board Sets', 'School Supplies > Storage > Locker Accessories',
    'Office Supplies > Desk Accessories > Desk Organizers', 'Office Supplies > Bags & Luggage > Laptop Bags & Cases',
    'Computers & Accessories > Tablets & Accessories > Tablet Accessories')
nonseasonal = (p.cat_L1.isin(['Breakroom', 'Cleaning', 'Furniture']) & ~S('Furniture > Desks > Student Desks')) | \
    p.segment.isin(['Office Supplies > Mailing, Packing & Shipping', 'Office Supplies > Labels & Label Makers',
                    'Office Supplies > Business Forms & Bookkeeping', 'Office Supplies > Retail Store Supplies',
                    'Paper > Cash Register & Thermal Rolls']) | \
    S('Electronics > Office Equipment > Shredders', 'Electronics > Office Equipment > Time Clocks',
      'Electronics > Office Equipment > Projectors', 'Electronics > Phones & Accessories > Single-Line Phones',
      'Electronics > Phones & Accessories > Multi-Line Phones')

# eligibility flags (back-to-school)
p['tx_bts'] = (core_list & (price < 100)) | (bags & (price < 100)) | (calc & (price < 100)) | (tx_list_only & (price < 100))
p['fl_bts'] = (core_list & (price <= 50)) | (fl_list_only & (price <= 50)) | (bags & (price <= 100)) | \
    (calc & (price <= 1500)) | (fl_tech_sub & (price <= 1500)) | (ink & (price <= 1500)) | \
    (S('School Supplies > Teacher Supplies > Flash Cards') & (price <= 30)) | \
    (S('Office Supplies > Bags & Luggage > Totes & Handbags') & (price <= 100))

# mutually exclusive analysis groups
g = pd.Series('other', index=p.index)
g[nonseasonal] = 'nonseasonal_control'
g[bts_inelig] = 'bts_ineligible'
g[(core_list | bags | calc | tx_list_only | fl_list_only | fl_tech_sub | ink)] = 'price_cap_excluded'  # in a listed category but above both caps
g[p.tx_bts & p.fl_bts] = 'both_eligible'
g[p.tx_bts & ~p.fl_bts] = 'tx_only'
g[~p.tx_bts & p.fl_bts & ink] = 'fl_only_ink'
g[~p.tx_bts & p.fl_bts & ~ink] = 'fl_only_tech_other'
p['bts_group'] = g

# finer reporting groups
f = pd.Series('', index=p.index)
f[core_list & (price <= 50)] = 'core_supplies_le50'
f[core_list & (price > 50) & (price < 100)] = 'core_supplies_50to100'
f[bags & (price < 100)] = 'backpacks_lt100'
f[bags & (price >= 100)] = 'backpacks_ge100'
f[calc & (price < 100)] = 'calculators_lt100'
f[calc & (price >= 100)] = 'calculators_ge100'
f[S('Paper > Copy & Printer Paper > Copy & Multipurpose Paper', 'Paper > Copy & Printer Paper > Colored Paper')] = 'copy_colored_paper'
f[S('Paper > Index Cards > Index Cards', 'Office Supplies > Writing Supplies > Pencil Sharpeners', 'Art Supplies > Coloring & Drawing > Chalk')] = 'index_sharpener_chalk'
f[fl_list_only] = 'staplers_staples'
f[ink] = 'ink_toner'
f[fl_tech_sub & p.segment.isin(['Computers & Accessories > Laptop Computers', 'Computers & Accessories > Desktop Computers'])
  | S('Computers & Accessories > Tablets & Accessories > Tablets')] = 'computers'
f[fl_tech_sub & p.segment.eq('Computers & Accessories > Printers')] = 'printers'
f[fl_tech_sub & (f == '')] = 'computer_accessories'
f[S('Office Supplies > Calendars & Planners > Planners')] = 'planners'
f[bts_inelig & (f == '')] = 'other_bts_ineligible'
p['bts_fine'] = f

# ---------- emergency preparation (TX, April) & FL permanent exemption ----------
t = p.title.str.lower()
std_batt = re.compile(r'\b(aaa|aa|c|d|9v|9-volt|6v|6-volt)\b')
is_batt_seg = ss.str.contains('Batteries & Power Protection > (?:Alkaline|Rechargeable|Lithium|AV) Batteries', regex=True)
batt_std = is_batt_seg & t.apply(lambda s: bool(std_batt.search(s))) & ~t.str.contains('coin|button|cordless phone|cr2|123|2032|silver oxide|dvd|cd-r')
batt_other = (is_batt_seg | ss.eq('Electronics > Batteries & Power Protection > Watch, Calculator & Specialty Batteries')) & ~batt_std & ~t.str.contains('dvd|cd-r')
lights = t.str.contains('flashlight') & ~t.str.contains('alarm')
firstaid = ss.eq('Breakroom > First Aid > First Aid Kits') & t.str.contains('first aid')
phonepower = ss.eq('Electronics > Batteries & Power Protection > Chargers & Adapters') & t.str.contains('power bank|wall charger|car charger|charger') & ~t.str.contains('cable|laptop|power strip|surge')
smoke = t.str.contains('smoke detector|smoke alarm|carbon monoxide|fire extinguisher') & ~t.str.contains('sign')
e = pd.Series('', index=p.index)
e[batt_std & (price < 75)] = 'ep_std_batteries'
e[lights & (price < 75)] = 'ep_lights'
e[firstaid & (price < 75)] = 'ep_first_aid'
e[phonepower & (price < 75)] = 'ep_phone_power'
e[smoke & (price < 75)] = 'ep_smoke_fire'
e[batt_other] = 'ctl_specialty_batteries'
e[ss.eq('Electronics > Batteries & Power Protection > Chargers & Adapters') & t.str.contains('cable')] = 'ctl_charging_cables'
e[ss.eq('Electronics > Batteries & Power Protection > Power & Surge Protectors') | ss.eq('Electronics > Batteries & Power Protection > UPS Battery Backup')] = 'ctl_surge_ups'
p['ep_group'] = e
p['fl_perm_exempt'] = batt_std | smoke

cols = ['product_id', 'title', 'cat_L1', 'subsegment', 'median_price_usd', 'revenue_usd', 'tx_bts', 'fl_bts',
        'bts_group', 'bts_fine', 'ep_group', 'fl_perm_exempt']
p[cols].to_csv(f'{OUT}/th1_product_eligibility.csv', index=False)

tot = p.revenue_usd.sum()
s = p.groupby('bts_group').agg(n_products=('product_id', 'size'), revenue_m=('revenue_usd', lambda x: x.sum()/1e6))
s['rev_share'] = s.revenue_m * 1e6 / tot
print(s.round(3).to_string())
s2 = p[p.bts_fine != ''].groupby(['bts_fine']).agg(n=('product_id', 'size'), revenue_m=('revenue_usd', lambda x: x.sum()/1e6),
                                                   tx=('tx_bts', 'mean'), fl=('fl_bts', 'mean'))
print(s2.round(2).to_string())
s3 = p[p.ep_group != ''].groupby('ep_group').agg(n=('product_id', 'size'), revenue_m=('revenue_usd', lambda x: x.sum()/1e6))
print(s3.round(2).to_string())
print('FL permanent-exempt products:', p.fl_perm_exempt.sum(), 'rev $m', round(p.loc[p.fl_perm_exempt, 'revenue_usd'].sum()/1e6, 2))
pd.concat([s.assign(table='bts_group'), s2.assign(table='bts_fine'), s3.assign(table='ep_group')]).to_csv(f'{OUT}/th1_group_summary.csv')
